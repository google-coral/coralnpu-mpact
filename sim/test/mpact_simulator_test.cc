// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "sim/hw_sim/coralnpu_simulator.h"
#include "googletest/include/gtest/gtest.h"

namespace {

constexpr uint32_t kUsageFaultMcause = 25;

// RV32I / RVV / CoralNPU instruction encodings.
constexpr uint32_t kAddiX1X0_42 = 0x02a00093u;   // addi x1, x0, 42
constexpr uint32_t kLuiX2_0x10 = 0x00010137u;    // lui x2, 0x10 (x2 = 0x10000)
constexpr uint32_t kSwX1_0X2 = 0x00112023u;      // sw x1, 0(x2)
constexpr uint32_t kLwX3_0X2 = 0x00012183u;      // lw x3, 0(x2)
constexpr uint32_t kVsetivli4E32 = 0xcd027057u;  // vsetivli x0, 4, e32, m1
constexpr uint32_t kVmvVI_V0_5 = 0x5e02b057u;    // vmv.v.i v0, 5 (mask 0b0101)
constexpr uint32_t kVse32V0X2 = 0x02016027u;     // vse32.v v0, (x2)
constexpr uint32_t kVle32V1X2 = 0x02016087u;     // vle32.v v1, (x2)
constexpr uint32_t kVse32V1X2Masked = 0x000160a7u;  // vse32.v v1, (x2), v0.t
constexpr uint32_t kVle32V2X2Masked = 0x00016107u;  // vle32.v v2, (x2), v0.t
constexpr uint32_t kCsrwMepcX2 = 0x34111073u;       // csrw mepc, x2
constexpr uint32_t kMpause = 0x08000073u;           // mpause
constexpr uint32_t kEbreak = 0x00100073u;           // ebreak
constexpr uint32_t kWfi = 0x10500073u;              // wfi

struct TraceEntry {
  uint32_t pc;
  uint32_t encoding;
  std::string disassembly;
};

struct MemoryAccess {
  uint32_t address;
  uint32_t size;
  bool is_store;
};

void LoadProgram(CoralNPUSimulator* sim, uint32_t addr,
                 const std::vector<uint32_t>& instructions) {
  sim->WriteMem(addr, instructions.size() * sizeof(uint32_t),
                reinterpret_cast<const char*>(instructions.data()));
}

TEST(MpactSimulatorTest, TraceCallbackReportsEncodingAndDisasm) {
  std::unique_ptr<CoralNPUSimulator> sim(coralnpu_simulator_mpact_create());
  LoadProgram(sim.get(), /*addr=*/0x0, {kAddiX1X0_42, kMpause});

  std::vector<TraceEntry> trace;
  EXPECT_TRUE(sim->SetTraceCallback(
      [&](uint32_t pc, uint32_t inst, std::string& disasm) {
        trace.push_back({pc, inst, disasm});
      },
      /*disasm=*/true));

  sim->Run(/*start_addr=*/0x0);
  ASSERT_TRUE(sim->WaitForTermination(/*timeout=*/0));

  ASSERT_EQ(trace.size(), 2u);
  EXPECT_EQ(trace[0].pc, 0x0u);
  EXPECT_EQ(trace[0].encoding, kAddiX1X0_42);
  EXPECT_FALSE(trace[0].disassembly.empty());
  EXPECT_EQ(trace[1].pc, 0x4u);
  EXPECT_EQ(trace[1].encoding, kMpause);
  EXPECT_FALSE(trace[1].disassembly.empty());

  // Clearing the callback stops reporting on subsequent runs.
  trace.clear();
  EXPECT_TRUE(sim->SetTraceCallback(nullptr, /*disasm=*/false));
  sim->Run(/*start_addr=*/0x0);
  ASSERT_TRUE(sim->WaitForTermination(/*timeout=*/0));
  EXPECT_TRUE(trace.empty());
}

TEST(MpactSimulatorTest, TraceCallbackWithoutDisasm) {
  std::unique_ptr<CoralNPUSimulator> sim(coralnpu_simulator_mpact_create());
  LoadProgram(sim.get(), /*addr=*/0x0, {kAddiX1X0_42, kMpause});

  std::vector<TraceEntry> trace;
  EXPECT_TRUE(sim->SetTraceCallback(
      [&](uint32_t pc, uint32_t inst, std::string& disasm) {
        trace.push_back({pc, inst, disasm});
      },
      /*disasm=*/false));

  sim->Run(/*start_addr=*/0x0);
  ASSERT_TRUE(sim->WaitForTermination(/*timeout=*/0));

  ASSERT_EQ(trace.size(), 2u);
  EXPECT_EQ(trace[0].pc, 0x0u);
  EXPECT_EQ(trace[0].encoding, kAddiX1X0_42);
  EXPECT_TRUE(trace[0].disassembly.empty());
  EXPECT_EQ(trace[1].pc, 0x4u);
  EXPECT_EQ(trace[1].encoding, kMpause);
  EXPECT_TRUE(trace[1].disassembly.empty());
}

TEST(MpactSimulatorTest, MemoryAccessCallbackReportsCoreDataOnly) {
  std::unique_ptr<CoralNPUSimulator> sim(coralnpu_simulator_mpact_create());
  std::vector<MemoryAccess> accesses;
  EXPECT_TRUE(sim->SetMemoryAccessCallback(
      [&](uint32_t address, uint32_t size, bool is_store) {
        accesses.push_back({address, size, is_store});
      }));

  // Host WriteMem before Run must not trigger the callback.
  LoadProgram(sim.get(), /*addr=*/0x0,
              {kLuiX2_0x10, kAddiX1X0_42, kSwX1_0X2, kLwX3_0X2, kVsetivli4E32,
               kVse32V0X2, kVle32V1X2, kMpause});
  EXPECT_TRUE(accesses.empty());

  sim->Run(/*start_addr=*/0x0);
  ASSERT_TRUE(sim->WaitForTermination(/*timeout=*/0));

  // Host ReadMem after Run must not trigger the callback.
  const size_t core_access_count = accesses.size();
  uint32_t word = 0;
  sim->ReadMem(/*addr=*/0x10000, sizeof(word), reinterpret_cast<char*>(&word));
  EXPECT_EQ(accesses.size(), core_access_count);

  // Expect 4B scalar store + 4B scalar load + 4x4B vector store + 4x4B vector
  // load at [0x10000, 0x10010), and no instruction fetches from 0x0..0x20.
  uint64_t read_bytes = 0;
  uint64_t write_bytes = 0;
  for (const MemoryAccess& access : accesses) {
    EXPECT_GE(access.address, 0x10000u);
    EXPECT_LT(access.address, 0x10010u);
    if (access.is_store) {
      write_bytes += access.size;
    } else {
      read_bytes += access.size;
    }
  }
  EXPECT_EQ(write_bytes, 20u);
  EXPECT_EQ(read_bytes, 20u);

  // Clearing the callback stops reporting on subsequent runs (and must not
  // invoke an empty callback on core data loads/stores).
  accesses.clear();
  EXPECT_TRUE(sim->SetMemoryAccessCallback(nullptr));
  sim->Run(/*start_addr=*/0x0);
  ASSERT_TRUE(sim->WaitForTermination(/*timeout=*/0));
  EXPECT_TRUE(accesses.empty());
}

TEST(MpactSimulatorTest, MemoryAccessCallbackSkipsMaskedVectorElements) {
  std::unique_ptr<CoralNPUSimulator> sim(coralnpu_simulator_mpact_create());
  std::vector<MemoryAccess> accesses;
  EXPECT_TRUE(sim->SetMemoryAccessCallback(
      [&](uint32_t address, uint32_t size, bool is_store) {
        accesses.push_back({address, size, is_store});
      }));

  // Mask v0 = 0b0101 activates lanes 0 (0x10000) and 2 (0x10008), masking off
  // lanes 1 (0x10004) and 3 (0x1000c).
  LoadProgram(sim.get(), /*addr=*/0x0,
              {kLuiX2_0x10, kVsetivli4E32, kVmvVI_V0_5, kVse32V1X2Masked,
               kVle32V2X2Masked, kMpause});
  sim->Run(/*start_addr=*/0x0);
  ASSERT_TRUE(sim->WaitForTermination(/*timeout=*/0));

  ASSERT_EQ(accesses.size(), 4u);
  EXPECT_EQ(accesses[0].address, 0x10000u);
  EXPECT_EQ(accesses[0].size, 4u);
  EXPECT_TRUE(accesses[0].is_store);
  EXPECT_EQ(accesses[1].address, 0x10008u);
  EXPECT_EQ(accesses[1].size, 4u);
  EXPECT_TRUE(accesses[1].is_store);
  EXPECT_EQ(accesses[2].address, 0x10000u);
  EXPECT_EQ(accesses[2].size, 4u);
  EXPECT_FALSE(accesses[2].is_store);
  EXPECT_EQ(accesses[3].address, 0x10008u);
  EXPECT_EQ(accesses[3].size, 4u);
  EXPECT_FALSE(accesses[3].is_store);
}

TEST(MpactSimulatorTest, ReadCoreStateAfterMpause) {
  std::unique_ptr<CoralNPUSimulator> sim(coralnpu_simulator_mpact_create());
  LoadProgram(sim.get(), /*addr=*/0x0, {kLuiX2_0x10, kCsrwMepcX2, kMpause});

  sim->Run(/*start_addr=*/0x0);
  ASSERT_TRUE(sim->WaitForTermination(/*timeout=*/0));

  CoralNPUCoreState state;
  ASSERT_TRUE(sim->ReadCoreState(&state));
  EXPECT_TRUE(state.halted);
  EXPECT_FALSE(state.fault);
  EXPECT_EQ(state.pc, 0xcu);
  EXPECT_EQ(state.mepc, 0x10000u);
  EXPECT_EQ(state.minstret, 3u);
  EXPECT_GE(sim->GetCycleCount(), 3u);
}

TEST(MpactSimulatorTest, ReadCoreStateAfterEbreakSetsUsageFault) {
  std::unique_ptr<CoralNPUSimulator> sim(coralnpu_simulator_mpact_create());
  LoadProgram(sim.get(), /*addr=*/0x0, {kAddiX1X0_42, kEbreak});

  sim->Run(/*start_addr=*/0x0);
  ASSERT_TRUE(sim->WaitForTermination(/*timeout=*/0));

  CoralNPUCoreState state;
  ASSERT_TRUE(sim->ReadCoreState(&state));
  EXPECT_TRUE(state.halted);
  EXPECT_TRUE(state.fault);
  EXPECT_EQ(state.mcause, kUsageFaultMcause);
  EXPECT_EQ(state.mtval, 0x4u);
}

TEST(MpactSimulatorTest, ReadCoreStateAfterWfiNotHalted) {
  std::unique_ptr<CoralNPUSimulator> sim(coralnpu_simulator_mpact_create());
  LoadProgram(sim.get(), /*addr=*/0x0, {kWfi});

  sim->Run(/*start_addr=*/0x0);
  ASSERT_TRUE(sim->WaitForTermination(/*timeout=*/0));

  CoralNPUCoreState state;
  ASSERT_TRUE(sim->ReadCoreState(&state));
  EXPECT_FALSE(state.halted);
  EXPECT_FALSE(state.fault);
}

TEST(MpactSimulatorTest, RunResetsCoreStatusAfterEbreak) {
  std::unique_ptr<CoralNPUSimulator> sim(coralnpu_simulator_mpact_create());
  LoadProgram(sim.get(), /*addr=*/0x0, {kEbreak, kMpause, kWfi});

  sim->Run(/*start_addr=*/0x0);
  ASSERT_TRUE(sim->WaitForTermination(/*timeout=*/0));
  CoralNPUCoreState state;
  ASSERT_TRUE(sim->ReadCoreState(&state));
  EXPECT_TRUE(state.halted);
  EXPECT_TRUE(state.fault);

  // Re-running on mpause clears the prior fault status.
  sim->Run(/*start_addr=*/0x4);
  ASSERT_TRUE(sim->WaitForTermination(/*timeout=*/0));
  ASSERT_TRUE(sim->ReadCoreState(&state));
  EXPECT_TRUE(state.halted);
  EXPECT_FALSE(state.fault);

  // Re-running on wfi clears the prior halted status.
  sim->Run(/*start_addr=*/0x8);
  ASSERT_TRUE(sim->WaitForTermination(/*timeout=*/0));
  ASSERT_TRUE(sim->ReadCoreState(&state));
  EXPECT_FALSE(state.halted);
  EXPECT_FALSE(state.fault);
}

TEST(MpactSimulatorTest, TraceCallbackAfterUntracedRunInvalidatesDecodeCache) {
  std::unique_ptr<CoralNPUSimulator> sim(coralnpu_simulator_mpact_create());
  LoadProgram(sim.get(), /*addr=*/0x0, {kAddiX1X0_42, kMpause});

  // First run executes without tracing, caching unwrapped instructions.
  sim->Run(/*start_addr=*/0x0);
  ASSERT_TRUE(sim->WaitForTermination(/*timeout=*/0));

  // Enabling tracing on a reused simulator must invalidate cached unwrapped
  // instructions so the trace callback receives all executed instructions.
  std::vector<TraceEntry> trace;
  EXPECT_TRUE(sim->SetTraceCallback(
      [&](uint32_t pc, uint32_t inst, std::string& disasm) {
        trace.push_back({pc, inst, disasm});
      },
      /*disasm=*/true));
  sim->Run(/*start_addr=*/0x0);
  ASSERT_TRUE(sim->WaitForTermination(/*timeout=*/0));

  ASSERT_EQ(trace.size(), 2u);
  EXPECT_EQ(trace[0].pc, 0x0u);
  EXPECT_EQ(trace[0].encoding, kAddiX1X0_42);
  EXPECT_FALSE(trace[0].disassembly.empty());
  EXPECT_EQ(trace[1].pc, 0x4u);
  EXPECT_EQ(trace[1].encoding, kMpause);
  EXPECT_FALSE(trace[1].disassembly.empty());

  // Switching back to untraced stops reporting and drops wrapped entries.
  trace.clear();
  EXPECT_TRUE(sim->SetTraceCallback(nullptr, /*disasm=*/false));
  sim->Run(/*start_addr=*/0x0);
  ASSERT_TRUE(sim->WaitForTermination(/*timeout=*/0));
  EXPECT_TRUE(trace.empty());

  // Re-enabling tracing invalidates the untraced entries again.
  EXPECT_TRUE(sim->SetTraceCallback(
      [&](uint32_t pc, uint32_t inst, std::string& disasm) {
        trace.push_back({pc, inst, disasm});
      },
      /*disasm=*/false));
  sim->Run(/*start_addr=*/0x0);
  ASSERT_TRUE(sim->WaitForTermination(/*timeout=*/0));

  ASSERT_EQ(trace.size(), 2u);
  EXPECT_EQ(trace[0].pc, 0x0u);
  EXPECT_EQ(trace[0].encoding, kAddiX1X0_42);
  EXPECT_TRUE(trace[0].disassembly.empty());
  EXPECT_EQ(trace[1].pc, 0x4u);
  EXPECT_EQ(trace[1].encoding, kMpause);
  EXPECT_TRUE(trace[1].disassembly.empty());
}

TEST(MpactSimulatorTest, SetTraceCallbackWhileRunningReturnsFalse) {
  std::unique_ptr<CoralNPUSimulator> sim(coralnpu_simulator_mpact_create());
  LoadProgram(sim.get(), /*addr=*/0x0, {kAddiX1X0_42, kMpause});

  std::vector<uint32_t> traced_pcs;
  bool mid_run_set_result = true;
  EXPECT_TRUE(sim->SetTraceCallback(
      [&](uint32_t pc, uint32_t /*inst*/, std::string& /*disasm*/) {
        traced_pcs.push_back(pc);
        if (pc == 0x0u) {
          mid_run_set_result = sim->SetTraceCallback(nullptr, /*disasm=*/false);
        }
      },
      /*disasm=*/false));

  sim->Run(/*start_addr=*/0x0);
  ASSERT_TRUE(sim->WaitForTermination(/*timeout=*/0));

  EXPECT_FALSE(mid_run_set_result);
  ASSERT_EQ(traced_pcs.size(), 2u);
  EXPECT_EQ(traced_pcs[0], 0x0u);
  EXPECT_EQ(traced_pcs[1], 0x4u);

  // Clearing the callback succeeds once the core has stopped.
  EXPECT_TRUE(sim->SetTraceCallback(nullptr, /*disasm=*/false));
}

TEST(MpactSimulatorTest, SetMemoryAccessCallbackWhileRunningReturnsFalse) {
  std::unique_ptr<CoralNPUSimulator> sim(coralnpu_simulator_mpact_create());
  LoadProgram(sim.get(), /*addr=*/0x0,
              {kLuiX2_0x10, kAddiX1X0_42, kSwX1_0X2, kLwX3_0X2, kMpause});

  std::vector<MemoryAccess> accesses;
  bool mid_run_set_result = true;
  EXPECT_TRUE(sim->SetMemoryAccessCallback(
      [&](uint32_t address, uint32_t size, bool is_store) {
        accesses.push_back({address, size, is_store});
        if (is_store) {
          mid_run_set_result = sim->SetMemoryAccessCallback(nullptr);
        }
      }));

  sim->Run(/*start_addr=*/0x0);
  ASSERT_TRUE(sim->WaitForTermination(/*timeout=*/0));

  EXPECT_FALSE(mid_run_set_result);
  ASSERT_EQ(accesses.size(), 2u);
  EXPECT_EQ(accesses[0].address, 0x10000u);
  EXPECT_TRUE(accesses[0].is_store);
  EXPECT_EQ(accesses[1].address, 0x10000u);
  EXPECT_FALSE(accesses[1].is_store);

  // Clearing the callback succeeds once the core has stopped.
  EXPECT_TRUE(sim->SetMemoryAccessCallback(nullptr));
}

}  // namespace
