// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "sim/coralnpu_m3_encoding.h"

#include <cstdint>
#include <memory>
#include <string>

#include "sim/coralnpu_m3_enums.h"
#include "sim/coralnpu_m3_user_decoder.h"
#include "sim/coralnpu_v2_state.h"
#include "googletest/include/gtest/gtest.h"
#include "riscv/riscv_register.h"
#include "riscv/riscv_state.h"
#include "riscv/riscv_vector_state.h"
#include "mpact/sim/generic/data_buffer.h"
#include "mpact/sim/generic/instruction.h"
#include "mpact/sim/generic/operand_interface.h"
#include "mpact/sim/util/memory/flat_demand_memory.h"

namespace {

using ::coralnpu::sim::CoralNPUM3Encoding;
using ::coralnpu::sim::CoralNPUM3UserDecoder;
using ::coralnpu::sim::CreateCoralNPUV2State;
using ::coralnpu::sim::kCoralNPUV2VectorByteLength;
using ::coralnpu::sim::MemoryPermission;
using ::mpact::sim::generic::DataBuffer;
using ::mpact::sim::generic::Instruction;
using ::mpact::sim::riscv::RiscVVectorState;
using ::mpact::sim::riscv::RiscVXlen;
using ::mpact::sim::riscv::RVFpRegister;
using ::mpact::sim::riscv::RVVectorRegister;
using ::mpact::sim::util::FlatDemandMemory;
using SlotEnum = ::coralnpu::sim::isa32_m3::SlotEnum;
using OpcodeEnum = ::coralnpu::sim::isa32_m3::OpcodeEnum;
using SourceOpEnum = ::coralnpu::sim::isa32_m3::SourceOpEnum;

TEST(CoralNPUM3EncodingTest, TestInvalidCsrIndex) {
  auto memory = std::make_unique<FlatDemandMemory>();
  auto state = CreateCoralNPUV2State("test", RiscVXlen::RV32, memory.get());
  CoralNPUM3Encoding encoding(state.get());

  // CSRRS with an invalid CSR index (e.g., 0xFFF).
  // CSRRS: inst[31:20] = csr, inst[19:15] = rs1, inst[14:12] = funct3,
  // inst[11:7] = rd, inst[6:0] = opcode.
  // Opcode for SYSTEM is 0x73. Funct3 for CSRRS is 0x2.
  uint32_t inst_word =
      (0xFFFU << 20) | (0x1U << 15) | (0x2U << 12) | (0x2U << 7) | 0x73U;
  encoding.ParseInstruction(inst_word);

  auto* source_op = encoding.GetSource(
      SlotEnum::kCoralnpuM3, 0, OpcodeEnum::kCsrrs, SourceOpEnum::kCsr, 0);

  ASSERT_NE(source_op, nullptr);
  // It should return an ImmediateOperand with the CSR index.
  EXPECT_EQ(source_op->AsUint32(0), 0xFFF);
  delete source_op;
}

TEST(CoralNPUM3EncodingTest, DecodesAndExecutesVfmergeVfWithFrs1) {
  auto memory = std::make_unique<FlatDemandMemory>();
  auto state = CreateCoralNPUV2State("test", RiscVXlen::RV32, memory.get());
  state->AddMemoryRegion(0x0, 0x1000, MemoryPermission::kReadExecute);
  RiscVVectorState rvv(state.get(), kCoralNPUV2VectorByteLength);
  for (int i = 0; i < 32; ++i) {
    state->AddRegister<RVVectorRegister>("v" + std::to_string(i),
                                         kCoralNPUV2VectorByteLength);
  }
  CoralNPUM3UserDecoder decoder(state.get(), memory.get());

  // vfmerge.vfm v12, v9, f14, v0
  constexpr uint32_t kVfmergeVfmWord = 0x5c975657U;
  DataBuffer* inst_db = state->db_factory()->Allocate<uint32_t>(1);
  inst_db->Set<uint32_t>(0, kVfmergeVfmWord);
  memory->Store(0x0, inst_db);
  inst_db->DecRef();

  Instruction* inst = decoder.DecodeInstruction(0x0);
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->opcode(), static_cast<int>(OpcodeEnum::kVfmergeVf));
  ASSERT_GE(inst->SourcesSize(), 2);

  state->GetRegister<RVFpRegister>("f14").first->data_buffer()->Set<uint64_t>(
      0, 0xffffffff3f800000ULL);
  state->GetRegister<RVVectorRegister>("v14")
      .first->data_buffer()
      ->Set<uint32_t>(0, 0x40000000U);

  EXPECT_EQ(inst->Source(1)->AsUint64(0), 0xffffffff3f800000ULL);

  // Execute vfmerge.vfm with SEW=32, LMUL=1, VL=4, and mask v0 = 0b0101.
  rvv.SetVectorType(0b010'000);
  rvv.set_vector_length(4);
  state->GetRegister<RVVectorRegister>("v0").first->data_buffer()->Set<uint8_t>(
      0, 0b0101U);
  auto* v9_db = state->GetRegister<RVVectorRegister>("v9").first->data_buffer();
  v9_db->Set<uint32_t>(0, 10U);
  v9_db->Set<uint32_t>(1, 20U);
  v9_db->Set<uint32_t>(2, 30U);
  v9_db->Set<uint32_t>(3, 40U);

  inst->Execute(nullptr);
  state->AdvanceDelayLines();

  auto* v12_db =
      state->GetRegister<RVVectorRegister>("v12").first->data_buffer();
  EXPECT_EQ(v12_db->Get<uint32_t>(0), 0x3f800000U);
  EXPECT_EQ(v12_db->Get<uint32_t>(1), 20U);
  EXPECT_EQ(v12_db->Get<uint32_t>(2), 0x3f800000U);
  EXPECT_EQ(v12_db->Get<uint32_t>(3), 40U);

  inst->DecRef();
}

}  // namespace
