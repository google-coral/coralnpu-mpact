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

#include "sim/coralnpu_m4_encoding.h"

#include <cstdint>
#include <memory>

#include "sim/coralnpu_m4_enums.h"
#include "sim/coralnpu_m4_state.h"
#include "googletest/include/gtest/gtest.h"
#include "riscv/riscv_state.h"
#include "mpact/sim/util/memory/flat_demand_memory.h"

namespace {

using ::coralnpu::sim::CoralNPUM4Encoding;
using ::coralnpu::sim::CreateCoralNPUM4State;
using ::mpact::sim::riscv::RiscVXlen;
using ::mpact::sim::util::FlatDemandMemory;
using OpcodeEnum = ::coralnpu::sim::isa32_m4::OpcodeEnum;
using SlotEnum = ::coralnpu::sim::isa32_m4::SlotEnum;

// Builds a VConfig (OP-V configuration) instruction word from its fields.
constexpr uint32_t kOpcodeOpV = 0b101'0111;

// RISC-V V/Zvt configuration instruction func7 and func3 field values.
constexpr uint32_t kFunc7Msetmtype = 0b100'0010;
constexpr uint32_t kFunc7MsetDimension = 0b100'0100;
constexpr uint32_t kFunc7Vsetvl = 0b100'0000;
constexpr uint32_t kFunc7VtzeroDiscardMv = 0b010'0001;
constexpr uint32_t kFunc7VtmvTV = 0b010'1111;

constexpr uint32_t kFunc3Opmvv = 0b111;
constexpr uint32_t kFunc3Opmvx = 0b110;

// Dimension register select (rs2 for kFunc7MsetDimension).
constexpr uint32_t kDimTn = 0;
constexpr uint32_t kDimTm = 1;
constexpr uint32_t kDimTk = 2;

// Vector memory load/store instruction field values.
constexpr uint32_t kOpcodeLoadFp = 0b000'0111;
constexpr uint32_t kOpcodeStoreFp = 0b010'0111;
constexpr uint32_t kWidthUnitStride = 0b111;
constexpr uint32_t kNfE8 = 0b000;
constexpr uint32_t kNfE16 = 0b001;
constexpr uint32_t kNfE32 = 0b010;
constexpr uint32_t kNfE64 = 0b011;

// Matrix multiply instruction field values.
constexpr uint32_t kOpcodeOpVe = 0b111'0111;
constexpr uint32_t kFunc6VMatrix = 0b111'100;
constexpr uint32_t kFunc3Vtmmu = 0b000;
constexpr uint32_t kFunc3Vtfmm = 0b001;
constexpr uint32_t kAltDisabled = 0;
constexpr uint32_t kAltEnabled = 1;

uint32_t MakeVConfig(uint32_t func7, uint32_t rs2, uint32_t rs1, uint32_t func3,
                     uint32_t rd) {
  return (func7 << 25) | (rs2 << 20) | (rs1 << 15) | (func3 << 12) | (rd << 7) |
         kOpcodeOpV;
}

class CoralNPUM4EncodingTest : public ::testing::Test {
 protected:
  CoralNPUM4EncodingTest()
      : memory_(std::make_unique<FlatDemandMemory>()),
        state_(CreateCoralNPUM4State("test", RiscVXlen::RV32, memory_.get())),
        encoding_(state_.get()) {}

  OpcodeEnum Decode(uint32_t inst_word) {
    encoding_.ParseInstruction(inst_word);
    return encoding_.GetOpcode(SlotEnum::kCoralnpuM4, 0);
  }

  std::unique_ptr<FlatDemandMemory> memory_;
  std::unique_ptr<::coralnpu::sim::CoralNPUM4State> state_;
  CoralNPUM4Encoding encoding_;
};

TEST_F(CoralNPUM4EncodingTest, DecodesMsetmtype) {
  EXPECT_EQ(Decode(MakeVConfig(/*func7=*/kFunc7Msetmtype, /*rs2=*/2, /*rs1=*/1,
                               /*func3=*/kFunc3Opmvv, /*rd=*/0)),
            OpcodeEnum::kMsetmtype);
}

TEST_F(CoralNPUM4EncodingTest, DecodesMsetmtypei) {
  // opc1=4, altfmt=0, opc2=4, vsew=0, opc3=4, opc4=0, mtwiden=1
  // func7 = 0b1000100, rs2=4, rs1=1 (with rd=0)
  EXPECT_EQ(Decode(MakeVConfig(/*func7=*/kFunc7MsetDimension, /*rs2=*/4,
                               /*rs1=*/1, /*func3=*/kFunc3Opmvv, /*rd=*/0)),
            OpcodeEnum::kMsetmtypei);
}

TEST_F(CoralNPUM4EncodingTest, DecodesMsettn) {
  EXPECT_EQ(Decode(MakeVConfig(/*func7=*/kFunc7MsetDimension, /*rs2=*/kDimTn,
                               /*rs1=*/1, /*func3=*/kFunc3Opmvv, /*rd=*/2)),
            OpcodeEnum::kMsettn);
}

TEST_F(CoralNPUM4EncodingTest, DecodesMsettm) {
  EXPECT_EQ(Decode(MakeVConfig(/*func7=*/kFunc7MsetDimension, /*rs2=*/kDimTm,
                               /*rs1=*/1, /*func3=*/kFunc3Opmvv, /*rd=*/2)),
            OpcodeEnum::kMsettm);
}

TEST_F(CoralNPUM4EncodingTest, DecodesMsettk) {
  EXPECT_EQ(Decode(MakeVConfig(/*func7=*/kFunc7MsetDimension, /*rs2=*/kDimTk,
                               /*rs1=*/1, /*func3=*/kFunc3Opmvv, /*rd=*/2)),
            OpcodeEnum::kMsettk);
}

// A vsetvl (func7 == 0b100'0000) must NOT decode as a matrix config op.
TEST_F(CoralNPUM4EncodingTest, VsetvlIsNotMatrixConfig) {
  OpcodeEnum op = Decode(MakeVConfig(/*func7=*/kFunc7Vsetvl, /*rs2=*/0,
                                     /*rs1=*/1, /*func3=*/kFunc3Opmvv,
                                     /*rd=*/2));
  EXPECT_NE(op, OpcodeEnum::kMsetmtype);
  EXPECT_NE(op, OpcodeEnum::kMsettn);
  EXPECT_NE(op, OpcodeEnum::kMsettm);
  EXPECT_NE(op, OpcodeEnum::kMsettk);
}

TEST_F(CoralNPUM4EncodingTest, DecodesVtzero) {
  EXPECT_EQ(Decode(MakeVConfig(/*func7=*/kFunc7VtzeroDiscardMv, /*rs2=*/30,
                               /*rs1=*/0, /*func3=*/kFunc3Opmvx, /*rd=*/4)),
            OpcodeEnum::kVtzero);
}

TEST_F(CoralNPUM4EncodingTest, DecodesVtdiscard) {
  EXPECT_EQ(Decode(MakeVConfig(/*func7=*/kFunc7VtzeroDiscardMv, /*rs2=*/28,
                               /*rs1=*/0, /*func3=*/kFunc3Opmvx, /*rd=*/0)),
            OpcodeEnum::kVtdiscard);
}

TEST_F(CoralNPUM4EncodingTest, DecodesVtmv_v_t) {
  EXPECT_EQ(Decode(MakeVConfig(/*func7=*/kFunc7VtzeroDiscardMv, /*rs2=*/31,
                               /*rs1=*/12, /*func3=*/kFunc3Opmvx, /*rd=*/5)),
            OpcodeEnum::kVtmvVT);
}

TEST_F(CoralNPUM4EncodingTest, DecodesVtmv_t_v) {
  EXPECT_EQ(Decode(MakeVConfig(/*func7=*/kFunc7VtmvTV, /*rs2=*/9, /*rs1=*/10,
                               /*func3=*/kFunc3Opmvx, /*rd=*/11)),
            OpcodeEnum::kVtmvTV);
}

uint32_t MakeVMem(uint32_t nf, uint32_t mew, uint32_t mop, uint32_t vm,
                  uint32_t rs2, uint32_t rs1, uint32_t width, uint32_t rd,
                  uint32_t opcode) {
  return (nf << 29) | (mew << 28) | (mop << 26) | (vm << 25) | (rs2 << 20) |
         (rs1 << 15) | (width << 12) | (rd << 7) | opcode;
}

TEST_F(CoralNPUM4EncodingTest, DecodesVtle8) {
  EXPECT_EQ(Decode(MakeVMem(/*nf=*/kNfE8, /*mew=*/1, /*mop=*/0, /*vm=*/1,
                            /*rs2=*/0, /*rs1=*/4, /*width=*/kWidthUnitStride,
                            /*rd=*/2, /*opcode=*/kOpcodeLoadFp)),
            OpcodeEnum::kVtle8);
}

TEST_F(CoralNPUM4EncodingTest, DecodesVtle16) {
  EXPECT_EQ(Decode(MakeVMem(/*nf=*/kNfE16, /*mew=*/1, /*mop=*/0, /*vm=*/1,
                            /*rs2=*/0, /*rs1=*/4, /*width=*/kWidthUnitStride,
                            /*rd=*/2, /*opcode=*/kOpcodeLoadFp)),
            OpcodeEnum::kVtle16);
}

TEST_F(CoralNPUM4EncodingTest, DecodesVtle32) {
  EXPECT_EQ(Decode(MakeVMem(/*nf=*/kNfE32, /*mew=*/1, /*mop=*/0, /*vm=*/1,
                            /*rs2=*/0, /*rs1=*/4, /*width=*/kWidthUnitStride,
                            /*rd=*/2, /*opcode=*/kOpcodeLoadFp)),
            OpcodeEnum::kVtle32);
}

TEST_F(CoralNPUM4EncodingTest, DecodesVtle64) {
  EXPECT_EQ(Decode(MakeVMem(/*nf=*/kNfE64, /*mew=*/1, /*mop=*/0, /*vm=*/1,
                            /*rs2=*/0, /*rs1=*/4, /*width=*/kWidthUnitStride,
                            /*rd=*/2, /*opcode=*/kOpcodeLoadFp)),
            OpcodeEnum::kVtle64);
}

TEST_F(CoralNPUM4EncodingTest, DecodesVtse8) {
  EXPECT_EQ(Decode(MakeVMem(/*nf=*/kNfE8, /*mew=*/1, /*mop=*/0, /*vm=*/1,
                            /*rs2=*/0, /*rs1=*/4, /*width=*/kWidthUnitStride,
                            /*rd=*/2, /*opcode=*/kOpcodeStoreFp)),
            OpcodeEnum::kVtse8);
}

TEST_F(CoralNPUM4EncodingTest, DecodesVtse16) {
  EXPECT_EQ(Decode(MakeVMem(/*nf=*/kNfE16, /*mew=*/1, /*mop=*/0, /*vm=*/1,
                            /*rs2=*/0, /*rs1=*/4, /*width=*/kWidthUnitStride,
                            /*rd=*/2, /*opcode=*/kOpcodeStoreFp)),
            OpcodeEnum::kVtse16);
}

TEST_F(CoralNPUM4EncodingTest, DecodesVtse32) {
  EXPECT_EQ(Decode(MakeVMem(/*nf=*/kNfE32, /*mew=*/1, /*mop=*/0, /*vm=*/1,
                            /*rs2=*/0, /*rs1=*/4, /*width=*/kWidthUnitStride,
                            /*rd=*/2, /*opcode=*/kOpcodeStoreFp)),
            OpcodeEnum::kVtse32);
}

TEST_F(CoralNPUM4EncodingTest, DecodesVtse64) {
  EXPECT_EQ(Decode(MakeVMem(/*nf=*/kNfE64, /*mew=*/1, /*mop=*/0, /*vm=*/1,
                            /*rs2=*/0, /*rs1=*/4, /*width=*/kWidthUnitStride,
                            /*rd=*/2, /*opcode=*/kOpcodeStoreFp)),
            OpcodeEnum::kVtse64);
}

uint32_t MakeVMatrix(uint32_t func6, uint32_t vm, uint32_t rs2, uint32_t rs1,
                     uint32_t func3, uint32_t mtile, uint32_t alt) {
  uint32_t mtd = (mtile << 1) | (alt & 1);
  return (func6 << 26) | (vm << 25) | (rs2 << 20) | (rs1 << 15) |
         (func3 << 12) | (mtd << 7) | kOpcodeOpVe;
}

TEST_F(CoralNPUM4EncodingTest, DecodesVtmmu_tvv) {
  EXPECT_EQ(Decode(MakeVMatrix(/*func6=*/kFunc6VMatrix, /*vm=*/1, /*rs2=*/4,
                               /*rs1=*/3, /*func3=*/kFunc3Vtmmu, /*mtile=*/2,
                               /*alt=*/kAltDisabled)),
            OpcodeEnum::kVtmmuTvv);
}

TEST_F(CoralNPUM4EncodingTest, DecodesVtmms_tvv) {
  EXPECT_EQ(Decode(MakeVMatrix(/*func6=*/kFunc6VMatrix, /*vm=*/1, /*rs2=*/4,
                               /*rs1=*/3, /*func3=*/kFunc3Vtmmu, /*mtile=*/2,
                               /*alt=*/kAltEnabled)),
            OpcodeEnum::kVtmmsTvv);
}

TEST_F(CoralNPUM4EncodingTest, DecodesVtfmm_tvv) {
  EXPECT_EQ(Decode(MakeVMatrix(/*func6=*/kFunc6VMatrix, /*vm=*/1, /*rs2=*/4,
                               /*rs1=*/3, /*func3=*/kFunc3Vtfmm, /*mtile=*/2,
                               /*alt=*/kAltDisabled)),
            OpcodeEnum::kVtfmmTvv);
}

TEST_F(CoralNPUM4EncodingTest, DecodesVtfmm_alt_tvv) {
  EXPECT_EQ(Decode(MakeVMatrix(/*func6=*/kFunc6VMatrix, /*vm=*/1, /*rs2=*/4,
                               /*rs1=*/3, /*func3=*/kFunc3Vtfmm, /*mtile=*/2,
                               /*alt=*/kAltEnabled)),
            OpcodeEnum::kVtfmmAltTvv);
}

}  // namespace
