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

// Execution tests for the M4 matrix-multiply and tile move/load/store
// instructions: decode real instruction words, execute, and check tile state.

#include <cstdint>
#include <memory>
#include <utility>  // NOLINT(misc-include-cleaner)

#include "sim/coralnpu_m4_state.h"
#include "sim/coralnpu_m4_user_decoder.h"
#include "sim/coralnpu_v2_state.h"
#include "googlemock/include/gmock/gmock.h"
#include "googletest/include/gtest/gtest.h"
#include "absl/status/status_matchers.h"  // NOLINT(misc-include-cleaner)
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "riscv/riscv_register.h"
#include "riscv/riscv_state.h"
#include "riscv/riscv_vector_state.h"
#include "riscv/riscv_zvt_state.h"
#include "mpact/sim/generic/instruction.h"
#include "mpact/sim/generic/type_helpers.h"
#include "mpact/sim/util/memory/flat_demand_memory.h"

/* start - new test macros */
#define ABSL_EXPECT_OK(expression) \
  EXPECT_THAT(expression, ::absl_testing::IsOk())
#define ABSL_ASSERT_OK(expression) \
  ASSERT_THAT(expression, ::absl_testing::IsOk())
/* end - new test macros */

/* start - helper test macro */
#define CONCAT_INNER(a, b) a##b
#define CONCAT(a, b) CONCAT_INNER(a, b)
#define ASSERT_OK_AND_ASSIGN(lhs, rexpr)                      \
  auto CONCAT(status_or_line_, __LINE__) = (rexpr);           \
  ABSL_ASSERT_OK(CONCAT(status_or_line_, __LINE__));               \
  lhs = std::move(CONCAT(status_or_line_, __LINE__)).value();
/* end - helper test macro */

namespace {

using ::mpact::sim::generic::operator*;  // NOLINT(misc-unused-using-decls)
struct InstructionDeleter {
  void operator()(::mpact::sim::generic::Instruction* inst) const {
    if (inst) inst->DecRef();
  }
};
using SafeInstruction =
    std::unique_ptr<::mpact::sim::generic::Instruction, InstructionDeleter>;

using ::coralnpu::sim::CoralNPUM4State;
using ::coralnpu::sim::CoralNPUM4UserDecoder;
using ::coralnpu::sim::MemoryPermission;
using ::mpact::sim::generic::Instruction;
using ::mpact::sim::riscv::kRiscVMtypeCsrIndex;
using ::mpact::sim::riscv::RiscVVectorState;
using ::mpact::sim::riscv::RiscVXlen;
using ::mpact::sim::riscv::RiscVZvtMatrixState;
using ::mpact::sim::riscv::RV32Register;
using ::mpact::sim::riscv::RVVectorRegister;
using ::mpact::sim::util::FlatDemandMemory;

using ::coralnpu::sim::kCoralNPUV2DefaultDtcmLength;
using ::coralnpu::sim::kCoralNPUV2DefaultDtcmStartAddress;
using ::coralnpu::sim::kCoralNPUV2DefaultExtmemLength;
using ::coralnpu::sim::kCoralNPUV2DefaultExtmemStartAddress;
using ::coralnpu::sim::kCoralNPUV2DefaultItcmLength;
using ::coralnpu::sim::kCoralNPUV2DefaultItcmStartAddress;
using ::coralnpu::sim::kCoralNPUV2VectorByteLength;

constexpr uint32_t kInstAddress = 0x1000;
constexpr uint32_t kDataAddress = 0x10000;
constexpr uint32_t kVstartCsrIndex = 0x008;

// RISC-V V/Zvt instruction encoding constants.
constexpr uint32_t kOpcodeOpV = 0b101'0111u;
constexpr uint32_t kOpcodeOpVe = 0b111'0111u;
constexpr uint32_t kFunc7Msetmtype = 0b100'0010;
constexpr uint32_t kFunc3Opmvv = 0b111;
constexpr uint32_t kFunc3Opmvx = 0b110;

constexpr uint32_t kFunc6VMatrix = 0b111'100;
constexpr uint32_t kFunc3Vtmms = 0b000;
constexpr uint32_t kFunc3Vtfmm = 0b001;
constexpr uint32_t kMtd0 = 0;
constexpr uint32_t kMtd1 = 1;

constexpr uint32_t kOpcodeVtle = 0b000'0111;
constexpr uint32_t kOpcodeVtse = 0b010'0111;
constexpr uint32_t kNfE8 = 0b000;
constexpr uint32_t kNfE16 = 0b001;
constexpr uint32_t kNfE32 = 0b010;
constexpr uint32_t kNfE64 = 0b011;

constexpr uint32_t kVectorTypeSew16 = 0b001u << 3;
constexpr uint32_t kVectorTypeAltfmt = 1u << 8;

// Helper to construct mtype from mtwiden, tk, and tm fields.
constexpr uint32_t MakeMtype(uint32_t mtwiden, uint32_t tk, uint32_t tm) {
  return (mtwiden & 0x3) | ((tk & 0x1F) << 5) | ((tm & 0x3FFF) << 10);
}

// Common mtype configurations.
constexpr uint32_t kMtypeTwiden4Tk2Tm2 =
    MakeMtype(/*mtwiden=*/3, /*tk=*/2, /*tm=*/2);
constexpr uint32_t kMtypeTwiden2Tk2Tm2 =
    MakeMtype(/*mtwiden=*/2, /*tk=*/2, /*tm=*/2);

// Builds an OP-V configuration word (vset-family layout).
uint32_t MakeVConfig(uint32_t func7, uint32_t rs2, uint32_t rs1, uint32_t func3,
                     uint32_t rd) {
  return (func7 << 25) | (rs2 << 20) | (rs1 << 15) | (func3 << 12) | (rd << 7) |
         kOpcodeOpV;
}

// Builds an OP-VE matrix-multiply word.
uint32_t MakeVMatrix(uint32_t func6, uint32_t vs2, uint32_t vs1, uint32_t func3,
                     uint32_t mtd) {
  return (func6 << 26) | (1u << 25) | (vs2 << 20) | (vs1 << 15) |
         (func3 << 12) | (mtd << 7) | kOpcodeOpVe;
}

// Builds an OP-V VArith-layout word (used by the tile move instructions).
uint32_t MakeVArith(uint32_t func6, uint32_t vs2, uint32_t vs1, uint32_t func3,
                    uint32_t vd) {
  return (func6 << 26) | (1u << 25) | (vs2 << 20) | (vs1 << 15) |
         (func3 << 12) | (vd << 7) | kOpcodeOpV;
}

// Builds a tile load/store (VMem) word: mew=1, mop=0, vm=1, width=0b111.
uint32_t MakeVtMem(uint32_t nf, uint32_t rs2, uint32_t rs1, uint32_t opcode) {
  return (nf << 29) | (1u << 28) | (1u << 25) | (rs2 << 20) | (rs1 << 15) |
         (0b111u << 12) | opcode;
}

// TSS (tile subset specifier): tile[30:27], pattern[26:24], index[23:0].
uint32_t MakeTss(int tile, int pattern, uint32_t index) {
  return (static_cast<uint32_t>(tile) << 27) |
         (static_cast<uint32_t>(pattern) << 24) | (index & 0xFFFFFF);
}

uint16_t Bf16Bits(float f) {
  uint32_t u;
  __builtin_memcpy(&u, &f, sizeof(u));
  return static_cast<uint16_t>(u >> 16);  // high 16 bits as the bf16 pattern.
}

class CoralNPUM4OpsTest : public ::testing::Test {
 protected:
  CoralNPUM4OpsTest()
      : memory_(std::make_unique<FlatDemandMemory>()),
        state_(coralnpu::sim::CreateCoralNPUM4State("test", RiscVXlen::RV32,
                                                    memory_.get())) {
    for (int i = 0; i < 32; i++) {
      state_->AddRegister<RV32Register>(absl::StrCat("x", i));
      state_->AddRegister<RVVectorRegister>(absl::StrCat("v", i),
                                            kCoralNPUV2VectorByteLength);
    }
    rvv_ = std::make_unique<RiscVVectorState>(state_.get(),
                                              kCoralNPUV2VectorByteLength);

    decoder_ =
        std::make_unique<CoralNPUM4UserDecoder>(state_.get(), memory_.get());
    state_->mstatus()->set_vs(1);
    state_->mstatus()->set_ms(1);
    state_->mstatus()->set_fs(1);
    state_->mstatus()->Submit();
    state_->AddMemoryRegion(kCoralNPUV2DefaultItcmStartAddress,
                            kCoralNPUV2DefaultItcmLength,
                            MemoryPermission::kReadExecute);
    state_->AddMemoryRegion(kCoralNPUV2DefaultDtcmStartAddress,
                            kCoralNPUV2DefaultDtcmLength,
                            MemoryPermission::kReadWrite);
    state_->AddMemoryRegion(kCoralNPUV2DefaultExtmemStartAddress,
                            kCoralNPUV2DefaultExtmemLength,
                            MemoryPermission::kReadWrite);
    state_->set_on_trap(
        [this](bool, uint64_t, uint64_t exception_code, uint64_t,
               const ::mpact::sim::generic::Instruction*) -> bool {
          was_trap_handler_called_ = true;
          last_trap_code_ = exception_code;
          return true;
        });
  }

  void SetUp() override {
    ASSERT_OK_AND_ASSIGN(matrix_, RiscVZvtMatrixState::Create(state_.get()));
    // Enum reflecting RISC-V privileged specification extension state.
    enum class ExtensionStatus : uint32_t {
      kOff = 0,
      kInitial = 1,
      kClean = 2,
      kDirty = 3,
    };
    if (enable_matrix_state_) {
      state_->mstatus()->set_ms(*ExtensionStatus::kDirty);
      state_->mstatus()->Submit();
    }
  }

  void SetXReg(int index, uint32_t value) {
    auto [reg, unused] =
        state_->GetRegister<RV32Register>(absl::StrCat("x", index));
    reg->data_buffer()->Set<uint32_t>(0, value);
  }

  template <typename T>
  void SetVreg(int v, absl::Span<const T> values) {
    auto [reg, unused] =
        state_->GetRegister<RVVectorRegister>(absl::StrCat("v", v));
    auto* db = reg->data_buffer();
    for (int i = 0; i < static_cast<int>(values.size()); i++) {
      db->Set<T>(i, values[i]);
    }
  }

  void Execute(uint32_t inst_word) {
    ::mpact::sim::riscv::SafeDataBuffer db(
        state_->db_factory()->Allocate<uint32_t>(1));
    db->Set<uint32_t>(0, inst_word);
    memory_->Store(kInstAddress, db.get());

    SafeInstruction inst(decoder_->DecodeInstruction(kInstAddress));
    inst->Execute(nullptr);
    state_->AdvanceDelayLines();
  }

  // Configures the matrix unit with the given mtype, vtype and tn (== vl).
  void Configure(uint32_t mtype, uint32_t vtype, int tn) {
    SetXReg(1, mtype);
    SetXReg(2, vtype);
    Execute(MakeVConfig(/*func7=*/kFunc7Msetmtype, /*rs2=*/2, /*rs1=*/1,
                        /*func3=*/kFunc3Opmvv, /*rd=*/0));
    rvv_->set_vector_length(tn);
  }

  std::unique_ptr<FlatDemandMemory> memory_;
  std::unique_ptr<CoralNPUM4State> state_;
  std::unique_ptr<RiscVVectorState> rvv_;
  std::unique_ptr<RiscVZvtMatrixState> matrix_;
  std::unique_ptr<CoralNPUM4UserDecoder> decoder_;
  bool was_trap_handler_called_ = false;
  uint64_t last_trap_code_ = 0;
  bool enable_matrix_state_ = true;
};

class CoralNPUM4OpsMatrixOffTest : public CoralNPUM4OpsTest {
 protected:
  void SetUp() override {
    enable_matrix_state_ = false;
    CoralNPUM4OpsTest::SetUp();
  }
};

TEST_F(CoralNPUM4OpsMatrixOffTest,
       Vtmms_MatrixStateOffTriggersIllegalInstruction) {
  // Execute a matrix math instruction: vtmms.tvv mt0, v8, v16 : func6=111100,
  // func3=000, alt=1 (mtd=1).
  Execute(MakeVMatrix(/*func6=*/kFunc6VMatrix, /*vs2=*/8, /*vs1=*/16,
                      /*func3=*/kFunc3Vtmms, /*mtd=*/kMtd1));
  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(last_trap_code_,
            *::mpact::sim::riscv::ExceptionCode::kIllegalInstruction);
}

// int8 x int8 -> int32, C = A^T * B for 2x2 matrices, K=2.
TEST_F(CoralNPUM4OpsTest, Vtmms_Int8Matmul) {
  // mtype: mtwiden=3 (TWIDEN=4), tk=2, tm=2. vtype: SEW=8, LMUL=1.
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/2);
  ASSERT_EQ(matrix_->tile_k(), 2);
  ASSERT_EQ(matrix_->tile_m(), 2);

  // A rows in v8 (k=0) and v10 (k=1) -- stride 8/KMAX = 2 registers.
  SetVreg<int8_t>(8, {1, 2});
  SetVreg<int8_t>(10, {3, 4});
  // B rows in v16 (k=0) and v18 (k=1).
  SetVreg<int8_t>(16, {5, 6});
  SetVreg<int8_t>(18, {7, 8});

  // vtmms.tvv mt0, v8, v16 : func6=111100, func3=000, alt=1 (mtd=1).
  Execute(MakeVMatrix(/*func6=*/kFunc6VMatrix, /*vs2=*/8, /*vs1=*/16,
                      /*func3=*/kFunc3Vtmms, /*mtd=*/kMtd1));

  // A^T*B = [[1,3],[2,4]] * [[5,6],[7,8]] = [[26,30],[38,44]].
  EXPECT_THAT(matrix_->GetElem<int32_t>(0, 0, 0, 32),
              ::absl_testing::IsOkAndHolds(26));
  EXPECT_THAT(matrix_->GetElem<int32_t>(0, 0, 1, 32),
              ::absl_testing::IsOkAndHolds(30));
  EXPECT_THAT(matrix_->GetElem<int32_t>(0, 1, 0, 32),
              ::absl_testing::IsOkAndHolds(38));
  EXPECT_THAT(matrix_->GetElem<int32_t>(0, 1, 1, 32),
              ::absl_testing::IsOkAndHolds(44));
}

// fp32 x fp32 -> fp32, K=1 (outer product).
TEST_F(CoralNPUM4OpsTest, Vtfmm_Fp32Matmul) {
  // mtype: mtwiden=1 (TWIDEN=1), tk=1, tm=2. vtype: SEW=32 (vsew=010).
  Configure(MakeMtype(/*mtwiden=*/1, /*tk=*/1, /*tm=*/2),
            /*vtype=*/(0b010u << 3), /*tn=*/2);
  ASSERT_EQ(matrix_->tile_k(), 1);

  SetVreg<float>(8, {1.0f, 2.0f});   // A row 0.
  SetVreg<float>(16, {3.0f, 4.0f});  // B row 0.

  // vtfmm.tvv mt0, v8, v16 : func6=111100, func3=001, alt=0 (mtd=0).
  Execute(MakeVMatrix(/*func6=*/kFunc6VMatrix, /*vs2=*/8, /*vs1=*/16,
                      /*func3=*/kFunc3Vtfmm, /*mtd=*/kMtd0));

  // Outer product [1,2]^T * [3,4] = [[3,4],[6,8]].
  EXPECT_THAT(matrix_->GetElem<float>(0, 0, 0, 32),
              ::absl_testing::IsOkAndHolds(::testing::FloatEq(3.0f)));
  EXPECT_THAT(matrix_->GetElem<float>(0, 0, 1, 32),
              ::absl_testing::IsOkAndHolds(::testing::FloatEq(4.0f)));
  EXPECT_THAT(matrix_->GetElem<float>(0, 1, 0, 32),
              ::absl_testing::IsOkAndHolds(::testing::FloatEq(6.0f)));
  EXPECT_THAT(matrix_->GetElem<float>(0, 1, 1, 32),
              ::absl_testing::IsOkAndHolds(::testing::FloatEq(8.0f)));
}

// bf16 x bf16 -> fp32, K=2.
TEST_F(CoralNPUM4OpsTest, VtfmmAlt_Bf16Matmul) {
  // mtype: mtwiden=2 (TWIDEN=2), tk=2, tm=2. vtype: SEW=16 (vsew=001,
  // altfmt=1).
  Configure(/*mtype=*/kMtypeTwiden2Tk2Tm2,
            /*vtype=*/kVectorTypeAltfmt | kVectorTypeSew16,
            /*tn=*/2);
  ASSERT_EQ(matrix_->tile_k(), 2);

  // bf16 values stored as the high 16 bits of the fp32 pattern. Rows at
  // v8 (k=0), v12 (k=1) -- stride 8/KMAX = 4 registers.
  SetVreg<uint16_t>(8, {Bf16Bits(1.0f), Bf16Bits(2.0f)});
  SetVreg<uint16_t>(12, {Bf16Bits(3.0f), Bf16Bits(4.0f)});
  SetVreg<uint16_t>(16, {Bf16Bits(5.0f), Bf16Bits(6.0f)});
  SetVreg<uint16_t>(20, {Bf16Bits(7.0f), Bf16Bits(8.0f)});

  // vtfmm.alt.tvv mt0, v8, v16 : func6=111100, func3=001, alt=1 (mtd=1).
  Execute(MakeVMatrix(/*func6=*/kFunc6VMatrix, /*vs2=*/8, /*vs1=*/16,
                      /*func3=*/kFunc3Vtfmm, /*mtd=*/kMtd1));

  // Same operands as the int8 case -> [[26,30],[38,44]].
  EXPECT_THAT(matrix_->GetElem<float>(0, 0, 0, 32),
              ::absl_testing::IsOkAndHolds(::testing::FloatEq(26.0f)));
  EXPECT_THAT(matrix_->GetElem<float>(0, 0, 1, 32),
              ::absl_testing::IsOkAndHolds(::testing::FloatEq(30.0f)));
  EXPECT_THAT(matrix_->GetElem<float>(0, 1, 0, 32),
              ::absl_testing::IsOkAndHolds(::testing::FloatEq(38.0f)));
  EXPECT_THAT(matrix_->GetElem<float>(0, 1, 1, 32),
              ::absl_testing::IsOkAndHolds(::testing::FloatEq(44.0f)));
}

// vtmms accumulates into the existing tile (C += A^T*B): running it twice
// doubles the result.
TEST_F(CoralNPUM4OpsTest, VtmmsAccumulates) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/2);
  SetVreg<int8_t>(8, {1, 2});
  SetVreg<int8_t>(10, {3, 4});
  SetVreg<int8_t>(16, {5, 6});
  SetVreg<int8_t>(18, {7, 8});
  uint32_t word = MakeVMatrix(/*func6=*/kFunc6VMatrix, /*vs2=*/8, /*vs1=*/16,
                              /*func3=*/kFunc3Vtmms, /*mtd=*/kMtd1);
  Execute(word);
  Execute(word);
  EXPECT_THAT(matrix_->GetElem<int32_t>(0, 0, 0, 32),
              ::absl_testing::IsOkAndHolds(52));  // 2 * 26.
  EXPECT_THAT(matrix_->GetElem<int32_t>(0, 1, 1, 32),
              ::absl_testing::IsOkAndHolds(88));  // 2 * 44.
}

// vtzero clears the tm x tn submatrix.
TEST_F(CoralNPUM4OpsTest, VtzeroClearsSubmatrix) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/2);
  for (int r = 0; r < 2; r++)
    for (int c = 0; c < 2; c++)
      ABSL_EXPECT_OK(matrix_->SetElem<int32_t>(0, r, c, 32, 99));
  // vtzero mt0: func6=010000, vs2=11110, vs1=0, func3=110, rd=tttt0 -> tile 0.
  Execute((0b010'000u << 26) | (1u << 25) | (0b11110u << 20) | (0b110u << 12) |
          0b101'0111u);
  for (int r = 0; r < 2; r++)
    for (int c = 0; c < 2; c++)
      EXPECT_THAT(matrix_->GetElem<int32_t>(0, r, c, 32),
                  ::absl_testing::IsOkAndHolds(0));
}

// vtmv.t.v then vtmv.v.t round-trips a vector through a tile row
// (TILE_ELEMENT_WIDTH = SEW).
TEST_F(CoralNPUM4OpsTest, VtmvRoundTrip) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/4);
  SetVreg<int8_t>(8, {10, 20, 30, 40});
  SetXReg(3, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));  // row 0.

  // vtmv.t.v: v8 -> tile0 row0. func6=010111, vs2=8, vs1(rs1)=3, func3=110.
  Execute(MakeVArith(/*func6=*/0b010'111, /*vs2=*/8, /*vs1=*/3,
                     /*func3=*/kFunc3Opmvx, /*vd=*/0));
  EXPECT_THAT(matrix_->GetElem<uint8_t>(0, 0, 0, 8),
              ::absl_testing::IsOkAndHolds(10));
  EXPECT_THAT(matrix_->GetElem<uint8_t>(0, 0, 3, 8),
              ::absl_testing::IsOkAndHolds(40));

  // vtmv.v.t: tile0 row0 -> v24. func6=010000, vs2=11111, vs1(rs1)=3, vd=24.
  Execute(MakeVArith(/*func6=*/0b010'000, /*vs2=*/0b11111, /*vs1=*/3,
                     /*func3=*/kFunc3Opmvx, /*vd=*/24));
  auto [reg, unused] = state_->GetRegister<RVVectorRegister>("v24");
  auto* v24 = reg->data_buffer();
  EXPECT_EQ(v24->Get<int8_t>(0), 10);
  EXPECT_EQ(v24->Get<int8_t>(1), 20);
  EXPECT_EQ(v24->Get<int8_t>(2), 30);
  EXPECT_EQ(v24->Get<int8_t>(3), 40);
}

// vtse32 then vtle32 round-trips a tile row through memory.
TEST_F(CoralNPUM4OpsTest, VtseVtleRoundTrip) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/2);
  ABSL_EXPECT_OK(matrix_->SetElem<int32_t>(0, 0, 0, 32, 0x11111111));
  ABSL_EXPECT_OK(matrix_->SetElem<int32_t>(0, 0, 1, 32, 0x22222222));

  SetXReg(5, kDataAddress);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));  // row 0.
  // vtse32 x4, (x5): nf=010 (eew 32), store-fp opcode.
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtse));

  // Memory now holds the two words.
  ::mpact::sim::riscv::SafeDataBuffer db(
      state_->db_factory()->Allocate<uint32_t>(2));
  memory_->Load(kDataAddress, db.get(), /*inst=*/nullptr, /*context=*/nullptr);
  EXPECT_EQ(db->Get<uint32_t>(0), 0x11111111u);
  EXPECT_EQ(db->Get<uint32_t>(1), 0x22222222u);

  // vtle32 x4, (x5) into tile0 row 1.
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/1));  // row 1.
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtle));
  EXPECT_THAT(matrix_->GetElem<int32_t>(0, 1, 0, 32),
              ::absl_testing::IsOkAndHolds(static_cast<int32_t>(0x11111111)));
  EXPECT_THAT(matrix_->GetElem<int32_t>(0, 1, 1, 32),
              ::absl_testing::IsOkAndHolds(static_cast<int32_t>(0x22222222)));
}

// vtse32 then vtle32 round-trips a full tile row through memory.
TEST_F(CoralNPUM4OpsTest, VtseVtleRoundTrip_FullRow) {
  // mtype=0x3 (eew=32), vtype=0, tn=16 to cover a larger row that exceeds te/2.
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/16);
  for (int i = 0; i < 16; i++) {
    ABSL_EXPECT_OK(matrix_->SetElem<int32_t>(0, 0, i, 32, 0x11111110 + i));
  }

  SetXReg(5, kDataAddress);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));  // row 0.
  // vtse32 x4, (x5)
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtse));

  // vtle32 x4, (x5) into tile0 row 1.
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/1));  // row 1.
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtle));

  for (int i = 0; i < 16; i++) {
    EXPECT_THAT(
        matrix_->GetElem<int32_t>(0, 1, i, 32),
        ::absl_testing::IsOkAndHolds(static_cast<int32_t>(0x11111110 + i)));
  }
}

TEST_F(CoralNPUM4OpsTest, DecoderInfo) {
  EXPECT_GT(decoder_->GetNumOpcodes(), 0);
  EXPECT_NE(decoder_->GetOpcodeName(0), nullptr);
}

TEST_F(CoralNPUM4OpsTest, DecoderInvalidAddress) {
  // Decode at address without execute permission
  SafeInstruction inst(decoder_->DecodeInstruction(0xDeadBeef));
  EXPECT_EQ(inst->size(), 1);
  inst->Execute(nullptr);
  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(last_trap_code_,
            *::mpact::sim::riscv::ExceptionCode::kInstructionAccessFault);
}

TEST_F(CoralNPUM4OpsTest, AsUint64) {
  ASSERT_OK_AND_ASSIGN(auto* csr,
                       state_->csr_set()->GetCsr(kRiscVMtypeCsrIndex));
  EXPECT_EQ(csr->AsUint64(), 0);
}

TEST_F(CoralNPUM4OpsTest, MemoryAccessFault) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/2);
  uint64_t trap_code = 0;
  uint64_t trap_val = 0;
  state_->set_on_trap([this, &trap_code, &trap_val](
                          bool, uint64_t trap_value, uint64_t exception_code,
                          uint64_t, const Instruction*) -> bool {
    was_trap_handler_called_ = true;
    trap_code = exception_code;
    trap_val = trap_value;
    return true;
  });

  // Base address 0xDeadBee0 is aligned to 4 bytes but unmapped.
  SetXReg(5, 0xDeadBee0);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));
  // vtse32 should trigger store access fault
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtse));
  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(trap_code, *::mpact::sim::riscv::ExceptionCode::kStoreAccessFault);

  // vtle32 should trigger load access fault
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtle));
  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(trap_code, *::mpact::sim::riscv::ExceptionCode::kLoadAccessFault);
}

TEST_F(CoralNPUM4OpsTest, MemoryAccessFaultBoundary) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/2);

  // Vector length is 2. For EEW=32, count=2, esize=4. Total bytes = 8.
  // Valid range is dtcm_start to dtcm_start + dtcm_length - 1.
  constexpr uint32_t kDtcmEnd =
      kCoralNPUV2DefaultDtcmStartAddress + kCoralNPUV2DefaultDtcmLength;
  const uint32_t last_valid_addr = kDtcmEnd - 8;

  // Test that last_valid_addr succeeds (will fail if esize > 4).
  SetXReg(5, last_valid_addr);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtse));  // vtse32
  EXPECT_FALSE(was_trap_handler_called_);

  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtle));  // vtle32
  EXPECT_FALSE(was_trap_handler_called_);

  uint64_t trap_code = 0;
  uint64_t trap_val = 0;
  state_->set_on_trap([this, &trap_code, &trap_val](
                          bool, uint64_t trap_value, uint64_t exception_code,
                          uint64_t, const Instruction*) -> bool {
    was_trap_handler_called_ = true;
    trap_code = exception_code;
    trap_val = trap_value;
    return true;
  });

  // Test that last_valid_addr + 4 fails (aligned, goes beyond DTCM bounds).
  SetXReg(5, last_valid_addr + 4);
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtse));  // vtse32
  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(trap_code, *::mpact::sim::riscv::ExceptionCode::kStoreAccessFault);

  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtle));  // vtle32
  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(trap_code, *::mpact::sim::riscv::ExceptionCode::kLoadAccessFault);
}

TEST_F(CoralNPUM4OpsTest, MemoryAccessFault_Vtse32_Mutant) {
  // te = 32 by default.
  // Original logic: tile_element_width=32, effective_tile_edge = te = 32.
  // Mutated logic: tile_element_width=32, effective_tile_edge = te / 2 = 16.
  // tn=32. count = min(tn, effective_tile_edge). Original: count=32. Mutated:
  // count=16.
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/32);

  constexpr uint32_t kDtcmEnd =
      kCoralNPUV2DefaultDtcmStartAddress + kCoralNPUV2DefaultDtcmLength;
  // We want to test accessing 32 elements (128 bytes).
  // If base = kDtcmEnd - 64.
  // 32 elements = 128 bytes. End = kDtcmEnd + 64 (Faults).
  // 16 elements = 64 bytes. End = kDtcmEnd (Does not fault).
  constexpr uint32_t kBaseOffsetFromEnd = 64;
  constexpr uint32_t kBaseAddress = kDtcmEnd - kBaseOffsetFromEnd;
  SetXReg(5, kBaseAddress);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));

  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtse));  // vtse32
  EXPECT_TRUE(was_trap_handler_called_);  // Original must trap. Mutant won't.
}

TEST_F(CoralNPUM4OpsTest, MemoryAccessFault_Vtse64_Mutant) {
  // te = 32 by default.
  // Original logic: tile_element_width=64, effective_tile_elements = te / 2
  // = 16. Mutated logic: effective_tile_elements = (te / 2) + 1 = 17. With tn =
  // 32, count = min(tn, effective_tile_elements). Original count = 16 (16 * 8
  // bytes = 128 bytes). Mutated count = 17 (17 * 8 bytes = 136 bytes).
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/32);

  constexpr uint32_t kDtcmEnd =
      kCoralNPUV2DefaultDtcmStartAddress + kCoralNPUV2DefaultDtcmLength;
  constexpr uint32_t kBaseOffsetFromEnd = 16 * sizeof(uint64_t);
  constexpr uint32_t kBaseAddress = kDtcmEnd - kBaseOffsetFromEnd;
  SetXReg(5, kBaseAddress);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));

  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE64, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtse));  // vtse64
  EXPECT_FALSE(was_trap_handler_called_);  // Original succeeds. Mutant faults.
}

// vtse64 then vtle64 round-trips a tile row through memory.
TEST_F(CoralNPUM4OpsTest, VtseVtle64RoundTrip) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/2);
  ABSL_EXPECT_OK(matrix_->SetElem<int64_t>(0, 0, 0, 64, 0x1111111122222222ll));
  ABSL_EXPECT_OK(matrix_->SetElem<int64_t>(0, 0, 1, 64, 0x3333333344444444ll));

  SetXReg(5, kDataAddress);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));  // row 0.
  // vtse64 x4, (x5): nf=011 (eew 64), store-fp opcode.
  Execute(MakeVtMem(/*nf=*/kNfE64, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtse));

  // Memory now holds the two double words.
  ::mpact::sim::riscv::SafeDataBuffer db(
      state_->db_factory()->Allocate<uint64_t>(2));
  memory_->Load(kDataAddress, db.get(), /*inst=*/nullptr, /*context=*/nullptr);
  EXPECT_EQ(db->Get<uint64_t>(0), 0x1111111122222222ll);
  EXPECT_EQ(db->Get<uint64_t>(1), 0x3333333344444444ll);

  // vtle64 x4, (x5) into tile0 row 1.
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/1));  // row 1.
  Execute(MakeVtMem(/*nf=*/kNfE64, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtle));
  EXPECT_THAT(
      matrix_->GetElem<int64_t>(0, 1, 0, 64),
      ::absl_testing::IsOkAndHolds(static_cast<int64_t>(0x1111111122222222ll)));
  EXPECT_THAT(
      matrix_->GetElem<int64_t>(0, 1, 1, 64),
      ::absl_testing::IsOkAndHolds(static_cast<int64_t>(0x3333333344444444ll)));
}

TEST_F(CoralNPUM4OpsTest, CoralNPUM4Vtle_Success) {
  // Read within ITCM (ReadExecute) works nicely.
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/2);
  // Write some data manually via MPact simulation API to 0x1100 (inside ITCM)
  ::mpact::sim::riscv::SafeDataBuffer db(
      state_->db_factory()->Allocate<uint32_t>(2));
  db->Set<uint32_t>(0, 0xAAAAAAAAu);
  db->Set<uint32_t>(1, 0xBBBBBBBBu);
  memory_->Store(0x1100, db.get());

  SetXReg(5, 0x1100);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtle));  // vtle32
  EXPECT_FALSE(was_trap_handler_called_);
  EXPECT_EQ((matrix_->GetElem<int32_t>(0, 0, 0, 32).value_or(0)),
            static_cast<int32_t>(0xAAAAAAAAu));
  EXPECT_EQ((matrix_->GetElem<int32_t>(0, 0, 1, 32).value_or(0)),
            static_cast<int32_t>(0xBBBBBBBBu));
}

TEST_F(CoralNPUM4OpsTest, CoralNPUM4Vtse_Success) {
  // Write within DTCM (ReadWrite) works nicely.
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/2);
  ABSL_EXPECT_OK(matrix_->SetElem<int32_t>(0, 0, 0, 32, 0xAAAAAAAAu));
  ABSL_EXPECT_OK(matrix_->SetElem<int32_t>(0, 0, 1, 32, 0xBBBBBBBBu));

  // DTCM starts at kCoralNPUV2DefaultDtcmStartAddress
  uint32_t dtcm_addr = kCoralNPUV2DefaultDtcmStartAddress;
  SetXReg(5, dtcm_addr);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtse));  // vtse32
  EXPECT_FALSE(was_trap_handler_called_);

  ::mpact::sim::riscv::SafeDataBuffer db(
      state_->db_factory()->Allocate<uint32_t>(2));
  memory_->Load(dtcm_addr, db.get(), /*inst=*/nullptr, /*context=*/nullptr);
  EXPECT_EQ(db->Get<uint32_t>(0), 0xAAAAAAAAu);
  EXPECT_EQ(db->Get<uint32_t>(1), 0xBBBBBBBBu);
}

TEST_F(CoralNPUM4OpsTest, CoralNPUM4Vtle_ITCMBoundary) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/2);
  constexpr uint32_t kItcmEnd =
      kCoralNPUV2DefaultItcmStartAddress + kCoralNPUV2DefaultItcmLength;
  const uint32_t last_valid_addr = kItcmEnd - 8;

  // ITCM ends at kItcmEnd. Accessing 2 32-bit elements = 8 bytes.
  // Address last_valid_addr + 8 = kItcmEnd -> succeeds.
  SetXReg(5, last_valid_addr);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtle));  // vtle32
  EXPECT_FALSE(was_trap_handler_called_);

  uint64_t trap_code = 0;
  uint64_t trap_val = 0;
  state_->set_on_trap([this, &trap_code, &trap_val](
                          bool, uint64_t trap_value, uint64_t exception_code,
                          uint64_t, const Instruction*) -> bool {
    was_trap_handler_called_ = true;
    trap_code = exception_code;
    trap_val = trap_value;
    return true;
  });

  // Address last_valid_addr + 4 -> fails (goes beyond ITCM bounds)
  SetXReg(5, last_valid_addr + 4);
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtle));  // vtle32
  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(trap_code, *::mpact::sim::riscv::ExceptionCode::kLoadAccessFault);
  EXPECT_EQ(trap_val, last_valid_addr + 4);
}

TEST_F(CoralNPUM4OpsTest, CoralNPUM4Vtse_ITCMBoundary) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/2);
  constexpr uint32_t kItcmEnd =
      kCoralNPUV2DefaultItcmStartAddress + kCoralNPUV2DefaultItcmLength;
  const uint32_t last_valid_addr = kItcmEnd - 8;

  uint64_t trap_code = 0;
  uint64_t trap_val = 0;
  state_->set_on_trap([this, &trap_code, &trap_val](
                          bool, uint64_t trap_value, uint64_t exception_code,
                          uint64_t, const Instruction*) -> bool {
    was_trap_handler_called_ = true;
    trap_code = exception_code;
    trap_val = trap_value;
    return true;
  });

  // ITCM does not have write permission! Any store to ITCM will fault.
  // Address inside ITCM, but store to read-only region
  SetXReg(5, last_valid_addr);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtse));  // vtse32
  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(trap_code, *::mpact::sim::riscv::ExceptionCode::kStoreAccessFault);
  EXPECT_EQ(trap_val, last_valid_addr);

  // Address spanning boundary cross outside ITCM, still faults (Access Fault)
  SetXReg(5, last_valid_addr + 4);
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtse));  // vtse32
  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(trap_code, *::mpact::sim::riscv::ExceptionCode::kStoreAccessFault);
  EXPECT_EQ(trap_val, last_valid_addr + 4);
}

TEST_F(CoralNPUM4OpsTest, CoralNPUM4Vtle_DTCMBoundary) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/2);

  constexpr uint32_t kDtcmEnd =
      kCoralNPUV2DefaultDtcmStartAddress + kCoralNPUV2DefaultDtcmLength;
  const uint32_t last_valid_addr = kDtcmEnd - 8;

  // DTCM ends at kDtcmEnd. Accessing 2 32-bit elements = 8 bytes.
  // Address last_valid_addr + 8 = kDtcmEnd -> succeeds.
  SetXReg(5, last_valid_addr);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtle));  // vtle32
  EXPECT_FALSE(was_trap_handler_called_);

  uint64_t trap_code = 0;
  uint64_t trap_val = 0;
  state_->set_on_trap([this, &trap_code, &trap_val](
                          bool, uint64_t trap_value, uint64_t exception_code,
                          uint64_t, const Instruction*) -> bool {
    was_trap_handler_called_ = true;
    trap_code = exception_code;
    trap_val = trap_value;
    return true;
  });

  // Address last_valid_addr + 4 -> fails (aligned, goes beyond DTCM bounds)
  SetXReg(5, last_valid_addr + 4);
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtle));  // vtle32
  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(trap_code, *::mpact::sim::riscv::ExceptionCode::kLoadAccessFault);
  EXPECT_EQ(trap_val, last_valid_addr + 4);
}

TEST_F(CoralNPUM4OpsTest, CoralNPUM4Vtse_DTCMBoundary) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/2);

  constexpr uint32_t kDtcmEnd =
      kCoralNPUV2DefaultDtcmStartAddress + kCoralNPUV2DefaultDtcmLength;
  const uint32_t last_valid_addr = kDtcmEnd - 8;

  // DTCM ends at kDtcmEnd. Accessing 2 32-bit elements = 8 bytes.
  // Address last_valid_addr + 8 = kDtcmEnd -> succeeds.
  SetXReg(5, last_valid_addr);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtse));  // vtse32
  EXPECT_FALSE(was_trap_handler_called_);

  uint64_t trap_code = 0;
  uint64_t trap_val = 0;
  state_->set_on_trap([this, &trap_code, &trap_val](
                          bool, uint64_t trap_value, uint64_t exception_code,
                          uint64_t, const Instruction*) -> bool {
    was_trap_handler_called_ = true;
    trap_code = exception_code;
    trap_val = trap_value;
    return true;
  });

  // Address last_valid_addr + 4 -> fails (aligned, goes beyond DTCM bounds)
  SetXReg(5, last_valid_addr + 4);
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtse));  // vtse32
  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(trap_code, *::mpact::sim::riscv::ExceptionCode::kStoreAccessFault);
  EXPECT_EQ(trap_val, last_valid_addr + 4);
}

TEST_F(CoralNPUM4OpsTest, CoralNPUM4Vtle_ExtmemBoundaryPermissible) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/2);

  constexpr uint32_t kExtmemEnd =
      kCoralNPUV2DefaultExtmemStartAddress + kCoralNPUV2DefaultExtmemLength;
  const uint32_t last_valid_addr = kExtmemEnd - 8;

  // Extmem ends at kExtmemEnd. Accessing 2 32-bit elements = 8 bytes.
  // Address last_valid_addr + 8 = kExtmemEnd -> succeeds.
  SetXReg(5, last_valid_addr);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtle));  // vtle32
  EXPECT_FALSE(was_trap_handler_called_);
}

TEST_F(CoralNPUM4OpsTest, CoralNPUM4Vtse_ExtmemBoundaryPermissible) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/2);

  constexpr uint32_t kExtmemEnd =
      kCoralNPUV2DefaultExtmemStartAddress + kCoralNPUV2DefaultExtmemLength;
  const uint32_t last_valid_addr = kExtmemEnd - 8;

  // Extmem ends at kExtmemEnd. Accessing 2 32-bit elements = 8 bytes.
  // Address last_valid_addr + 8 = kExtmemEnd -> succeeds.
  SetXReg(5, last_valid_addr);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtse));  // vtse32
  EXPECT_FALSE(was_trap_handler_called_);
}

TEST_F(CoralNPUM4OpsTest, CoralNPUM4Vtle_GetMatrixStateIllegalInstruction) {
  // Remove the CSR to simulate GetMatrixState failure.
  EXPECT_TRUE(state_->csr_set()->RemoveCsr(kRiscVMtypeCsrIndex).ok());

  uint64_t trap_code = 0;
  uint64_t trap_val = 0;
  state_->set_on_trap([this, &trap_code, &trap_val](
                          bool, uint64_t trap_value, uint64_t exception_code,
                          uint64_t, const Instruction*) -> bool {
    was_trap_handler_called_ = true;
    trap_code = exception_code;
    trap_val = trap_value;
    return true;
  });

  was_trap_handler_called_ = false;
  // Execute vtle8 (mew=1, mop=0, width=0b111 -> MakeVtMem handles width, opcode
  // distinguishes). vtle8 opcode is 0b000'0111.
  Execute(MakeVtMem(/*nf=*/kNfE8, /*rs2=*/0, /*rs1=*/0,
                    /*opcode=*/kOpcodeVtle));

  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(trap_code,
            *::mpact::sim::riscv::ExceptionCode::kIllegalInstruction);
}

TEST_F(CoralNPUM4OpsTest,
       CoralNPUM4Vtle_UnconfiguredMatrixStateIllegalInstruction) {
  ASSERT_FALSE(matrix_->configured());

  uint64_t trap_code = 0;
  state_->set_on_trap([this, &trap_code](bool, uint64_t,
                                         uint64_t exception_code, uint64_t,
                                         const Instruction*) -> bool {
    was_trap_handler_called_ = true;
    trap_code = exception_code;
    return true;
  });

  state_->rv_vector()->set_vector_length(16);
  SetXReg(5, 0xDeadBee0);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtle));

  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(trap_code,
            *::mpact::sim::riscv::ExceptionCode::kIllegalInstruction);
}

TEST_F(CoralNPUM4OpsTest, CoralNPUM4Vtle_InvalidTssPatternIllegalInstruction) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/2);

  uint64_t trap_code = 0;
  state_->set_on_trap([this, &trap_code](bool, uint64_t,
                                         uint64_t exception_code, uint64_t,
                                         const Instruction*) -> bool {
    was_trap_handler_called_ = true;
    trap_code = exception_code;
    return true;
  });

  SetXReg(5, kDataAddress);
  // Pattern 2 exceeds kMaxValidTssPattern (1).
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/2, /*index=*/0));
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtle));

  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(trap_code,
            *::mpact::sim::riscv::ExceptionCode::kIllegalInstruction);
}

TEST_F(CoralNPUM4OpsTest, CoralNPUM4Vtle_InvalidTssIndexIllegalInstruction) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/2);

  uint64_t trap_code = 0;
  state_->set_on_trap([this, &trap_code](bool, uint64_t,
                                         uint64_t exception_code, uint64_t,
                                         const Instruction*) -> bool {
    was_trap_handler_called_ = true;
    trap_code = exception_code;
    return true;
  });

  SetXReg(5, kDataAddress);
  // Index 32 is >= effective_tile_elements (32).
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/32));
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtle));

  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(trap_code,
            *::mpact::sim::riscv::ExceptionCode::kIllegalInstruction);
}

TEST_F(CoralNPUM4OpsTest, CoralNPUM4Vtle_LoadAddressMisaligned) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/2);

  uint64_t trap_code = 0;
  uint64_t trap_val = 0;
  state_->set_on_trap([this, &trap_code, &trap_val](
                          bool, uint64_t trap_value, uint64_t exception_code,
                          uint64_t, const Instruction*) -> bool {
    was_trap_handler_called_ = true;
    trap_code = exception_code;
    trap_val = trap_value;
    return true;
  });

  // Base address 0x10001 is misaligned for 16-bit (2-byte) elements (in DTCM).
  SetXReg(5, 0x10001);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE16, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtle));  // vtle16

  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(trap_code,
            *::mpact::sim::riscv::ExceptionCode::kLoadAddressMisaligned);
  EXPECT_EQ(trap_val, 0x10001);
}

TEST_F(CoralNPUM4OpsTest, CoralNPUM4Vtle_ExtmemBoundaryViolation) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/2);

  constexpr uint32_t kExtmemEnd =
      kCoralNPUV2DefaultExtmemStartAddress + kCoralNPUV2DefaultExtmemLength;
  const uint32_t last_valid_addr = kExtmemEnd - 8;

  uint64_t trap_code = 0;
  uint64_t trap_val = 0;
  state_->set_on_trap([this, &trap_code, &trap_val](
                          bool, uint64_t trap_value, uint64_t exception_code,
                          uint64_t, const Instruction*) -> bool {
    was_trap_handler_called_ = true;
    trap_code = exception_code;
    trap_val = trap_value;
    return true;
  });

  // Address last_valid_addr + 4 -> fails (goes beyond Extmem bounds)
  SetXReg(5, last_valid_addr + 4);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtle));  // vtle32
  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(trap_code, *::mpact::sim::riscv::ExceptionCode::kLoadAccessFault);
  EXPECT_EQ(trap_val, last_valid_addr + 4);
}

TEST_F(CoralNPUM4OpsTest, CoralNPUM4Vtse_ExtmemBoundaryViolation) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/2);

  constexpr uint32_t kExtmemEnd =
      kCoralNPUV2DefaultExtmemStartAddress + kCoralNPUV2DefaultExtmemLength;
  const uint32_t last_valid_addr = kExtmemEnd - 8;

  uint64_t trap_code = 0;
  uint64_t trap_val = 0;
  state_->set_on_trap([this, &trap_code, &trap_val](
                          bool, uint64_t trap_value, uint64_t exception_code,
                          uint64_t, const Instruction*) -> bool {
    was_trap_handler_called_ = true;
    trap_code = exception_code;
    trap_val = trap_value;
    return true;
  });

  // Address last_valid_addr + 4 -> fails (goes beyond Extmem bounds)
  SetXReg(5, last_valid_addr + 4);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtse));  // vtse32
  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(trap_code, *::mpact::sim::riscv::ExceptionCode::kStoreAccessFault);
  EXPECT_EQ(trap_val, last_valid_addr + 4);
}

TEST_F(CoralNPUM4OpsTest, CoralNPUM4Vtse_StoreAddressMisaligned) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/2);

  uint64_t trap_code = 0;
  uint64_t trap_val = 0;
  state_->set_on_trap([this, &trap_code, &trap_val](
                          bool, uint64_t trap_value, uint64_t exception_code,
                          uint64_t, const Instruction*) -> bool {
    was_trap_handler_called_ = true;
    trap_code = exception_code;
    trap_val = trap_value;
    return true;
  });

  // Base address 0x10001 is misaligned for 16-bit (2-byte) elements (in DTCM).
  SetXReg(5, 0x10001);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE16, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtse));  // vtse16

  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(trap_code,
            *::mpact::sim::riscv::ExceptionCode::kStoreAddressMisaligned);
  EXPECT_EQ(trap_val, 0x10001);
}

TEST_F(CoralNPUM4OpsTest, CoralNPUM4Vtse_GetMatrixStateIllegalInstruction) {
  // Remove the CSR to simulate GetMatrixState failure.
  EXPECT_TRUE(state_->csr_set()->RemoveCsr(kRiscVMtypeCsrIndex).ok());

  uint64_t trap_code = 0;
  uint64_t trap_val = 0;
  state_->set_on_trap([this, &trap_code, &trap_val](
                          bool, uint64_t trap_value, uint64_t exception_code,
                          uint64_t, const Instruction*) -> bool {
    was_trap_handler_called_ = true;
    trap_code = exception_code;
    trap_val = trap_value;
    return true;
  });

  was_trap_handler_called_ = false;
  // Execute vtse8. vtse8 opcode is 0b010'0111.
  Execute(MakeVtMem(/*nf=*/kNfE8, /*rs2=*/0, /*rs1=*/0,
                    /*opcode=*/kOpcodeVtse));

  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(trap_code,
            *::mpact::sim::riscv::ExceptionCode::kIllegalInstruction);
}

TEST_F(CoralNPUM4OpsTest,
       CoralNPUM4Vtse_UnconfiguredMatrixStateIllegalInstruction) {
  ASSERT_FALSE(matrix_->configured());

  uint64_t trap_code = 0;
  state_->set_on_trap([this, &trap_code](bool, uint64_t,
                                         uint64_t exception_code, uint64_t,
                                         const Instruction*) -> bool {
    was_trap_handler_called_ = true;
    trap_code = exception_code;
    return true;
  });

  state_->rv_vector()->set_vector_length(16);
  SetXReg(5, 0xDeadBee0);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtse));

  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(trap_code,
            *::mpact::sim::riscv::ExceptionCode::kIllegalInstruction);
}

TEST_F(CoralNPUM4OpsTest, CoralNPUM4Vtse_InvalidTssPatternIllegalInstruction) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/2);

  uint64_t trap_code = 0;
  state_->set_on_trap([this, &trap_code](bool, uint64_t,
                                         uint64_t exception_code, uint64_t,
                                         const Instruction*) -> bool {
    was_trap_handler_called_ = true;
    trap_code = exception_code;
    return true;
  });

  SetXReg(5, kDataAddress);
  // Pattern 2 exceeds kMaxValidTssPattern (1).
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/2, /*index=*/0));
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtse));

  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(trap_code,
            *::mpact::sim::riscv::ExceptionCode::kIllegalInstruction);
}

TEST_F(CoralNPUM4OpsTest, CoralNPUM4Vtse_InvalidTssIndexIllegalInstruction) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/2);

  uint64_t trap_code = 0;
  state_->set_on_trap([this, &trap_code](bool, uint64_t,
                                         uint64_t exception_code, uint64_t,
                                         const Instruction*) -> bool {
    was_trap_handler_called_ = true;
    trap_code = exception_code;
    return true;
  });

  SetXReg(5, kDataAddress);
  // Index 32 is >= effective_tile_elements (32).
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/32));
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtse));

  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(trap_code,
            *::mpact::sim::riscv::ExceptionCode::kIllegalInstruction);
}

TEST_F(CoralNPUM4OpsTest, CoralNPUM4Vtle_VstartBoundaryPermissible) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/4);

  constexpr uint32_t kItcmEnd =
      kCoralNPUV2DefaultItcmStartAddress + kCoralNPUV2DefaultItcmLength;

  // With vstart=2, count=4, element_size=4 bytes
  // Only elements 2 and 3 are accessed. Memory from base+8 to base+16.
  // Address kItcmEnd - 16 + 16 = kItcmEnd (valid boundary).
  const uint32_t base_addr = kItcmEnd - 16;
  SetXReg(5, base_addr);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));
  state_->rv_vector()->set_vstart(2);
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtle));  // vtle32
  EXPECT_FALSE(was_trap_handler_called_);
  // Ensure vstart is cleared in the delegated execution
  EXPECT_EQ(state_->rv_vector()->vstart(), 0);
}

TEST_F(CoralNPUM4OpsTest, CoralNPUM4Vtle_VstartBoundaryViolation) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/4);

  constexpr uint32_t kExtmemEnd =
      kCoralNPUV2DefaultExtmemStartAddress + kCoralNPUV2DefaultExtmemLength;

  uint64_t trap_code = 0;
  uint64_t trap_val = 0;
  state_->set_on_trap([this, &trap_code, &trap_val](
                          bool, uint64_t trap_value, uint64_t exception_code,
                          uint64_t, const Instruction*) -> bool {
    was_trap_handler_called_ = true;
    trap_code = exception_code;
    trap_val = trap_value;
    return true;
  });

  // With vstart=2, count=4, element_size=4 bytes
  // Accessing elements 2 and 3. Memory from base+8 to base+16.
  // Address kExtmemEnd - 12 + 16 = kExtmemEnd + 4 (Violation)
  const uint32_t base_addr = kExtmemEnd - 12;
  SetXReg(5, base_addr);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));
  state_->rv_vector()->set_vstart(2);
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtle));  // vtle32

  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(trap_code, *::mpact::sim::riscv::ExceptionCode::kLoadAccessFault);
  // The dynamically evaluated trap_value should be base_addr + vstart *
  // element_size
  EXPECT_EQ(trap_val, base_addr + 8);
}

TEST_F(CoralNPUM4OpsTest, CoralNPUM4Vtse_VstartBoundaryPermissible) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/4);

  constexpr uint32_t kDtcmEnd =
      kCoralNPUV2DefaultDtcmStartAddress + kCoralNPUV2DefaultDtcmLength;

  // With vstart=2, count=4, element_size=4 bytes
  // Only elements 2 and 3 are accessed. Memory from base+8 to base+16.
  // Address kDtcmEnd - 16 + 16 = kDtcmEnd (valid boundary).
  const uint32_t base_addr = kDtcmEnd - 16;
  SetXReg(5, base_addr);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));
  state_->rv_vector()->set_vstart(2);
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtse));  // vtse32
  EXPECT_FALSE(was_trap_handler_called_);
  // Ensure vstart is cleared in the delegated execution
  EXPECT_EQ(state_->rv_vector()->vstart(), 0);
}

TEST_F(CoralNPUM4OpsTest, CoralNPUM4Vtse_VstartBoundaryViolation) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/4);

  constexpr uint32_t kExtmemEnd =
      kCoralNPUV2DefaultExtmemStartAddress + kCoralNPUV2DefaultExtmemLength;

  uint64_t trap_code = 0;
  uint64_t trap_val = 0;
  state_->set_on_trap([this, &trap_code, &trap_val](
                          bool, uint64_t trap_value, uint64_t exception_code,
                          uint64_t, const Instruction*) -> bool {
    was_trap_handler_called_ = true;
    trap_code = exception_code;
    trap_val = trap_value;
    return true;
  });

  // With vstart=2, count=4, element_size=4 bytes
  // Accessing elements 2 and 3. Memory from base+8 to base+16.
  // Address kExtmemEnd - 12 + 16 = kExtmemEnd + 4 (Violation)
  const uint32_t base_addr = kExtmemEnd - 12;
  SetXReg(5, base_addr);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));
  state_->rv_vector()->set_vstart(2);
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtse));  // vtse32

  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(trap_code, *::mpact::sim::riscv::ExceptionCode::kStoreAccessFault);
  // The dynamically evaluated trap_value should be base_addr + vstart *
  // element_size
  EXPECT_EQ(trap_val, base_addr + 8);
}

TEST_F(CoralNPUM4OpsTest, CoralNPUM4Vtse_VstartGreaterOrEqualCountSkipLimit) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/2);

  uint64_t trap_code = 0;
  uint64_t trap_val = 0;
  state_->set_on_trap([this, &trap_code, &trap_val](
                          bool, uint64_t trap_value, uint64_t exception_code,
                          uint64_t, const Instruction*) -> bool {
    was_trap_handler_called_ = true;
    trap_code = exception_code;
    trap_val = trap_value;
    return true;
  });

  SetXReg(5, 0xDeadBee0);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));
  // Override vstart
  auto vstart_or = state_->csr_set()->GetCsr(kVstartCsrIndex);
  ABSL_ASSERT_OK(vstart_or);
  (*vstart_or)->Write(static_cast<uint32_t>(16));
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtse));
  EXPECT_FALSE(was_trap_handler_called_);
  EXPECT_EQ(state_->rv_vector()->vstart(), 0);
}

class CoralNPUM4OpsMemoryBoundaryTest
    : public CoralNPUM4OpsTest,
      public ::testing::WithParamInterface<int> {
 protected:
  int nf() const { return GetParam(); }
  int element_size() const { return 1 << nf(); }
};

INSTANTIATE_TEST_SUITE_P(SubWordBoundary, CoralNPUM4OpsMemoryBoundaryTest,
                         ::testing::Values(0, 1, 2, 3),
                         [](const ::testing::TestParamInfo<int>& info) {
                           return absl::StrCat("EEW_", 8 << info.param);
                         });

TEST_P(CoralNPUM4OpsMemoryBoundaryTest, Vtle_ITCMBoundary) {
  int nf_val = nf();
  int elem_size = element_size();
  int tn = 2;
  int access_size = tn * elem_size;

  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/tn);
  constexpr uint32_t kItcmEnd =
      kCoralNPUV2DefaultItcmStartAddress + kCoralNPUV2DefaultItcmLength;
  const uint32_t last_valid_addr = kItcmEnd - access_size;

  // Valid access
  SetXReg(5, last_valid_addr);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/nf_val, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtle));
  EXPECT_FALSE(was_trap_handler_called_);

  uint64_t trap_code = 0;
  uint64_t trap_val = 0;
  state_->set_on_trap([this, &trap_code, &trap_val](
                          bool, uint64_t trap_value, uint64_t exception_code,
                          uint64_t, const Instruction*) -> bool {
    was_trap_handler_called_ = true;
    trap_code = exception_code;
    trap_val = trap_value;
    return true;
  });

  // Invalid access: overlap by element_size (aligned)
  SetXReg(5, last_valid_addr + elem_size);
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/nf_val, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtle));
  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(trap_code, *::mpact::sim::riscv::ExceptionCode::kLoadAccessFault);
}

TEST_P(CoralNPUM4OpsMemoryBoundaryTest, Vtse_DTCMBoundary) {
  int nf_val = nf();
  int elem_size = element_size();
  int tn = 2;
  int access_size = tn * elem_size;

  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/tn);
  constexpr uint32_t kDtcmEnd =
      kCoralNPUV2DefaultDtcmStartAddress + kCoralNPUV2DefaultDtcmLength;
  const uint32_t last_valid_addr = kDtcmEnd - access_size;

  // Valid access
  SetXReg(5, last_valid_addr);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/nf_val, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtse));
  EXPECT_FALSE(was_trap_handler_called_);

  uint64_t trap_code = 0;
  uint64_t trap_val = 0;
  state_->set_on_trap([this, &trap_code, &trap_val](
                          bool, uint64_t trap_value, uint64_t exception_code,
                          uint64_t, const Instruction*) -> bool {
    was_trap_handler_called_ = true;
    trap_code = exception_code;
    trap_val = trap_value;
    return true;
  });

  // Invalid access: overlap by element_size (aligned)
  SetXReg(5, last_valid_addr + elem_size);
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/nf_val, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtse));
  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(trap_code, *::mpact::sim::riscv::ExceptionCode::kStoreAccessFault);
}

TEST_P(CoralNPUM4OpsMemoryBoundaryTest, Vtle_DTCMBoundary) {
  int nf_val = nf();
  int elem_size = element_size();
  int tn = 2;
  int access_size = tn * elem_size;

  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/tn);
  constexpr uint32_t kDtcmEnd =
      kCoralNPUV2DefaultDtcmStartAddress + kCoralNPUV2DefaultDtcmLength;
  const uint32_t last_valid_addr = kDtcmEnd - access_size;

  // Valid access
  SetXReg(5, last_valid_addr);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/nf_val, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtle));
  EXPECT_FALSE(was_trap_handler_called_);

  uint64_t trap_code = 0;
  uint64_t trap_val = 0;
  state_->set_on_trap([this, &trap_code, &trap_val](
                          bool, uint64_t trap_value, uint64_t exception_code,
                          uint64_t, const Instruction*) -> bool {
    was_trap_handler_called_ = true;
    trap_code = exception_code;
    trap_val = trap_value;
    return true;
  });

  // Invalid access: overlap by element_size (aligned)
  SetXReg(5, last_valid_addr + elem_size);
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/nf_val, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtle));
  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(trap_code, *::mpact::sim::riscv::ExceptionCode::kLoadAccessFault);
}

TEST_F(CoralNPUM4OpsTest, CoralNPUM4Vtle_MstatusMsZeroDelegationOffset) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/2);
  state_->mstatus()->set_ms(0);  // Off
  state_->mstatus()->Submit();

  uint64_t trap_code = 0;
  uint64_t trap_val = 0;
  state_->set_on_trap([this, &trap_code, &trap_val](
                          bool, uint64_t trap_value, uint64_t exception_code,
                          uint64_t, const Instruction*) -> bool {
    was_trap_handler_called_ = true;
    trap_code = exception_code;
    trap_val = trap_value;
    return true;
  });

  // MS=0 bypasses permission checks and delegates to architecturally
  // constrained behavior
  SetXReg(5, 0xDeadBee0);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtle));
  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(trap_code,
            *::mpact::sim::riscv::ExceptionCode::kIllegalInstruction);
}

TEST_F(CoralNPUM4OpsTest, CoralNPUM4Vtle_VstartGreaterOrEqualCountSkipLimit) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/2);

  uint64_t trap_code = 0;
  uint64_t trap_val = 0;
  state_->set_on_trap([this, &trap_code, &trap_val](
                          bool, uint64_t trap_value, uint64_t exception_code,
                          uint64_t, const Instruction*) -> bool {
    was_trap_handler_called_ = true;
    trap_code = exception_code;
    trap_val = trap_value;
    return true;
  });

  SetXReg(5, 0xDeadBee0);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));
  // Override vstart
  auto vstart_or = state_->csr_set()->GetCsr(kVstartCsrIndex);
  ABSL_ASSERT_OK(vstart_or);
  (*vstart_or)->Write(static_cast<uint32_t>(16));
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtle));
  EXPECT_FALSE(was_trap_handler_called_);
  EXPECT_EQ(state_->rv_vector()->vstart(), 0);
}

TEST_F(CoralNPUM4OpsTest, CoralNPUM4Vtse_MstatusMsZeroDelegationOffset) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/2);
  state_->mstatus()->set_ms(0);  // Off
  state_->mstatus()->Submit();

  uint64_t trap_code = 0;
  state_->set_on_trap([this, &trap_code](bool, uint64_t,
                                         uint64_t exception_code, uint64_t,
                                         const Instruction*) -> bool {
    was_trap_handler_called_ = true;
    trap_code = exception_code;
    return true;
  });

  SetXReg(5, 0xDeadBee0);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtse));
  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(trap_code,
            *::mpact::sim::riscv::ExceptionCode::kIllegalInstruction);
}

TEST_F(CoralNPUM4OpsTest,
       CoralNPUM4Vtle_E64TileElementsDivTwoMinusOneVstartFault) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/32);
  // tile_elements() is 32. For eew_bits=64, effective_tile_elements is 32 / 2
  // = 16. With vstart = 15:
  // - Original: count = 16. vstart (15) < count (16), triggers memory check on
  // unmapped address and traps.
  // - Mutant (tile_elements() / 2 - 1): count = 15. vstart (15) >= count (15),
  // skips memory check and does not trap.
  auto vstart_or = state_->csr_set()->GetCsr(kVstartCsrIndex);
  ABSL_ASSERT_OK(vstart_or);
  (*vstart_or)->Write(static_cast<uint32_t>(15));

  uint64_t trap_code = 0;
  state_->set_on_trap([this, &trap_code](bool, uint64_t,
                                         uint64_t exception_code, uint64_t,
                                         const Instruction*) -> bool {
    was_trap_handler_called_ = true;
    trap_code = exception_code;
    return true;
  });

  SetXReg(5, 0xDeadBee0);  // Invalid memory address
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE64, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtle));
  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(trap_code, *::mpact::sim::riscv::ExceptionCode::kLoadAccessFault);
}

TEST_F(CoralNPUM4OpsTest,
       CoralNPUM4Vtse_E64TileElementsDivTwoMinusOneVstartFault) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/32);
  auto vstart_or = state_->csr_set()->GetCsr(kVstartCsrIndex);
  ABSL_ASSERT_OK(vstart_or);
  (*vstart_or)->Write(static_cast<uint32_t>(15));

  uint64_t trap_code = 0;
  state_->set_on_trap([this, &trap_code](bool, uint64_t,
                                         uint64_t exception_code, uint64_t,
                                         const Instruction*) -> bool {
    was_trap_handler_called_ = true;
    trap_code = exception_code;
    return true;
  });

  SetXReg(5, 0xDeadBee0);  // Invalid memory address
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE64, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtse));
  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(trap_code, *::mpact::sim::riscv::ExceptionCode::kStoreAccessFault);
}

TEST_F(CoralNPUM4OpsTest, CoralNPUM4Vtle_EffectiveTileElementsNonZero) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/32);

  // Case 1: eew_bits = 32, index = 16.
  // Original effective_tile_elements is 32 -> index 16 is valid and does not
  // trap. Mutant !(eew_bits < 64) sets effective_tile_elements = 16 -> index 16
  // falsely traps.
  was_trap_handler_called_ = false;
  SetXReg(5, kDataAddress);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/16));
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtle));
  EXPECT_FALSE(was_trap_handler_called_);

  // Case 2: eew_bits = 64, index = 15.
  // Original effective_tile_elements is 16 -> index 15 is valid and does not
  // trap. Mutant (: (tile_elements() / 2) - 1) sets effective_tile_elements =
  // 15 -> index 15 falsely traps.
  was_trap_handler_called_ = false;
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/15));
  Execute(MakeVtMem(/*nf=*/kNfE64, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtle));
  EXPECT_FALSE(was_trap_handler_called_);
}

TEST_F(CoralNPUM4OpsTest, CoralNPUM4Vtse_EffectiveTileElementsNonZero) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/32);

  // Case 1: eew_bits = 32, index = 16.
  was_trap_handler_called_ = false;
  SetXReg(5, kDataAddress);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/16));
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtse));
  EXPECT_FALSE(was_trap_handler_called_);

  // Case 2: eew_bits = 64, index = 15.
  was_trap_handler_called_ = false;
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/15));
  Execute(MakeVtMem(/*nf=*/kNfE64, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtse));
  EXPECT_FALSE(was_trap_handler_called_);
}

TEST_F(CoralNPUM4OpsTest, CoralNPUM4Vtle_E64TileElementsDivTwoVstartSkip) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/32);
  // effective_tile_elements for eew_bits=64 is tile_elements() / 2 = 16.
  // Setting vstart = 16 ensures vstart >= count (16 >= 16) and skips memory
  // access.
  auto vstart_or = state_->csr_set()->GetCsr(kVstartCsrIndex);
  ABSL_ASSERT_OK(vstart_or);
  (*vstart_or)->Write(static_cast<uint32_t>(16));

  SetXReg(5, 0xDeadBee0);  // Invalid memory address
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE64, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtle));
  EXPECT_FALSE(was_trap_handler_called_);
  EXPECT_EQ(state_->rv_vector()->vstart(), 0);
}

TEST_F(CoralNPUM4OpsTest,
       CoralNPUM4Vtle_E64IndexSixteenIllegalInstructionPrecedence) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/32);

  uint64_t trap_code = 0;
  state_->set_on_trap([this, &trap_code](bool, uint64_t,
                                         uint64_t exception_code, uint64_t,
                                         const Instruction*) -> bool {
    was_trap_handler_called_ = true;
    trap_code = exception_code;
    return true;
  });

  // Base address is unmapped. Index 16 exceeds effective_tile_elements (16).
  // Original: TSS index check traps with kIllegalInstruction.
  // Mutant (+ 1): effective_tile_elements = 17, so TSS check passes and
  // boundary check traps with kLoadAccessFault instead.
  SetXReg(5, 0xDeadBee0);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/16));
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE64, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtle));
  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(trap_code,
            *::mpact::sim::riscv::ExceptionCode::kIllegalInstruction);
}

TEST_F(CoralNPUM4OpsTest,
       CoralNPUM4Vtse_E64IndexSixteenIllegalInstructionPrecedence) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/32);

  uint64_t trap_code = 0;
  state_->set_on_trap([this, &trap_code](bool, uint64_t,
                                         uint64_t exception_code, uint64_t,
                                         const Instruction*) -> bool {
    was_trap_handler_called_ = true;
    trap_code = exception_code;
    return true;
  });

  SetXReg(5, 0xDeadBee0);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/16));
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE64, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtse));
  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(trap_code,
            *::mpact::sim::riscv::ExceptionCode::kIllegalInstruction);
}

TEST_F(CoralNPUM4OpsTest,
       CoralNPUM4Vtle_MisalignedAddressPrecedenceOverAccessFault) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/32);

  uint64_t trap_code = 0;
  uint64_t trap_val = 0;
  state_->set_on_trap([this, &trap_code, &trap_val](
                          bool, uint64_t trap_value, uint64_t exception_code,
                          uint64_t, const Instruction*) -> bool {
    was_trap_handler_called_ = true;
    trap_code = exception_code;
    trap_val = trap_value;
    return true;
  });

  // Base address 0xDeadBee1 is both misaligned for 32-bit (4-byte) and
  // unmapped. Original: Alignment check traps with kLoadAddressMisaligned.
  // Mutant (if (false)): Alignment check skipped, boundary check traps with
  // kLoadAccessFault.
  SetXReg(5, 0xDeadBee1);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtle));
  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(trap_code,
            *::mpact::sim::riscv::ExceptionCode::kLoadAddressMisaligned);
  EXPECT_EQ(trap_val, 0xDeadBee1);
}

TEST_F(CoralNPUM4OpsTest,
       CoralNPUM4Vtse_MisalignedAddressPrecedenceOverAccessFault) {
  Configure(kMtypeTwiden4Tk2Tm2, /*vtype=*/0, /*tn=*/32);

  uint64_t trap_code = 0;
  uint64_t trap_val = 0;
  state_->set_on_trap([this, &trap_code, &trap_val](
                          bool, uint64_t trap_value, uint64_t exception_code,
                          uint64_t, const Instruction*) -> bool {
    was_trap_handler_called_ = true;
    trap_code = exception_code;
    trap_val = trap_value;
    return true;
  });

  SetXReg(5, 0xDeadBee1);
  SetXReg(4, MakeTss(/*tile=*/0, /*pattern=*/0, /*index=*/0));
  was_trap_handler_called_ = false;
  Execute(MakeVtMem(/*nf=*/kNfE32, /*rs2=*/4, /*rs1=*/5,
                    /*opcode=*/kOpcodeVtse));
  EXPECT_TRUE(was_trap_handler_called_);
  EXPECT_EQ(trap_code,
            *::mpact::sim::riscv::ExceptionCode::kStoreAddressMisaligned);
  EXPECT_EQ(trap_val, 0xDeadBee1);
}

}  // namespace
