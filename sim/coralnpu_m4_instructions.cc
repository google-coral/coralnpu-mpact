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

#include "sim/coralnpu_m4_instructions.h"

#include <cstdint>

#include "sim/coralnpu_m4_state.h"
#include "riscv/riscv_state.h"
#include "riscv/riscv_vector_state.h"
#include "riscv/riscv_zvt_instructions.h"
#include "riscv/riscv_zvt_state.h"
#include "mpact/sim/generic/instruction.h"
#include "mpact/sim/generic/type_helpers.h"

namespace mpact::sim::riscv {

using ::mpact::sim::generic::operator*;  // NOLINT(misc-unused-using-decls)

namespace {

// Bit field extraction constants for Tile Subset Specifier (TSS).
// Zvt v0.4 TSS layout: tile[30:27], pattern[26:24], index[23:0].
constexpr int kTssPatternShift = 24;
constexpr uint32_t kTssPatternMask = 0x7;
constexpr uint32_t kTssIndexMask = 0xFFFFFF;
// Pattern encodings > 1 (0 = row, 1 = col) are reserved in Zvt v0.4.
constexpr int kMaxValidTssPattern = 1;

int TileSubsetCount(RiscVZvtMatrixState* matrix_state,
                    RiscVVectorState* vector_state, int tile_element_width) {
  const int effective_tile_elements = tile_element_width < 64
                                          ? matrix_state->tile_elements()
                                          : matrix_state->tile_elements() / 2;
  const int vl = vector_state->vector_length();
  return (vl < effective_tile_elements) ? vl : effective_tile_elements;
}

// Validates that the memory access specified by the tile subset specifier
// (TSS) and vector execution state falls within CoralNPU TCM boundaries and
// satisfies memory alignment and permission requirements. Traps on the
// instruction and returns false if validation fails; returns true otherwise.
bool CheckMemoryAccessBoundaryAndAlignment(
    coralnpu::sim::CoralNPUM4State* state, RiscVZvtMatrixState* matrix_state,
    const ::mpact::sim::generic::Instruction* inst, int eew_bits,
    coralnpu::sim::MemoryPermission perm) {
  // TODO(b/582423748): Deduplicate TSS decoding, vstart bounds, and alignment
  // checks with generic RiscVZvtVtle and RiscVZvtVtse in
  // third_party/mpact_riscv/riscv_zvt_instructions.cc in a follow-up CL (e.g.,
  // by sharing helpers or introducing a memory-permission callback).
  // TSS decoding
  uint32_t tss_enc =
      ::mpact::sim::generic::GetInstructionSource<uint32_t>(inst, 1);
  int pattern = (tss_enc >> kTssPatternShift) & kTssPatternMask;
  uint32_t index = tss_enc & kTssIndexMask;
  const int effective_tile_elements = eew_bits < 64
                                          ? matrix_state->tile_elements()
                                          : matrix_state->tile_elements() / 2;
  // 1: Reserved TSS verification
  // TODO(b/582423729): Decide whether to mask reserved TSS bits (pattern mod 2,
  // index mod ETE) to match CoralNPU RTL (zvt_ctrl.sv) or retain the
  // illegal-instruction trap during RTL co-simulation bringup.
  if (pattern > kMaxValidTssPattern || index >= effective_tile_elements) {
    state->Trap(
        /*is_interrupt=*/false, /*trap_value=*/0,
        *ExceptionCode::kIllegalInstruction, inst->address(), inst);
    return false;
  }

  auto* vector_state = state->rv_vector();
  const int count = TileSubsetCount(matrix_state, vector_state, eew_bits);
  const int vstart = vector_state->vstart();

  // 2: Zero-length (vstart >= count) check
  if (vstart >= count) {
    return true;
  }

  const uint64_t base =
      ::mpact::sim::generic::GetInstructionSource<uint64_t>(inst, 0);
  const int element_size = eew_bits / 8;
  const uint64_t vstart_addr = base + vstart * element_size;

  // 3: Alignment checks
  if (element_size > 1 && (vstart_addr % element_size) != 0) {
    state->Trap(
        /*is_interrupt=*/false, vstart_addr,
        *(perm == coralnpu::sim::MemoryPermission::kRead
              ? ExceptionCode::kLoadAddressMisaligned
              : ExceptionCode::kStoreAddressMisaligned),
        inst->address(), inst);
    return false;
  }

  // 4: Access boundaries
  // TODO(b/582423553): In a follow-up CL, replace this single-range check with
  // a per-element loop from vstart to count - 1 to report the exact faulting
  // element address (xtval) and index (vstart) on mid-transfer access faults
  // per Zvt v0.4 §12.1.1.6 and RVV §17.1.
  if (!state->HasPermission(vstart_addr, (count - vstart) * element_size,
                            perm)) {
    state->Trap(
        /*is_interrupt=*/false, vstart_addr,
        *(perm == coralnpu::sim::MemoryPermission::kRead
              ? ExceptionCode::kLoadAccessFault
              : ExceptionCode::kStoreAccessFault),
        inst->address(), inst);
    return false;
  }
  return true;
}

bool IsMatrixStateOff(coralnpu::sim::CoralNPUM4State* state) {
  return state->mstatus()->ms() == 0;
}

}  // namespace

void CoralNPUM4Vtle(int eew_bits,
                    const ::mpact::sim::generic::Instruction* inst) {
  auto m_result = GetMatrixState(inst);
  if (!m_result.ok()) {
    auto* rv_state = static_cast<RiscVState*>(inst->state());
    rv_state->Trap(/*is_interrupt=*/false, /*trap_value=*/0,
                   *ExceptionCode::kIllegalInstruction, inst->address(), inst);
    return;
  }
  auto* matrix_state = *m_result;
  auto* state =
      static_cast<coralnpu::sim::CoralNPUM4State*>(matrix_state->riscv_state());

  if (!IsMatrixStateOff(state) && matrix_state->configured()) {
    if (!CheckMemoryAccessBoundaryAndAlignment(
            state, matrix_state, inst, eew_bits,
            coralnpu::sim::MemoryPermission::kRead)) {
      return;
    }
  }

  RiscVZvtVtle(eew_bits, inst);
}

void CoralNPUM4Vtse(int eew_bits,
                    const ::mpact::sim::generic::Instruction* inst) {
  auto m_result = GetMatrixState(inst);
  if (!m_result.ok()) {
    auto* rv_state = static_cast<RiscVState*>(inst->state());
    rv_state->Trap(/*is_interrupt=*/false, /*trap_value=*/0,
                   *ExceptionCode::kIllegalInstruction, inst->address(), inst);
    return;
  }
  auto* matrix_state = *m_result;
  auto* state =
      static_cast<coralnpu::sim::CoralNPUM4State*>(matrix_state->riscv_state());

  if (!IsMatrixStateOff(state) && matrix_state->configured()) {
    if (!CheckMemoryAccessBoundaryAndAlignment(
            state, matrix_state, inst, eew_bits,
            coralnpu::sim::MemoryPermission::kWrite)) {
      return;
    }
  }

  RiscVZvtVtse(eew_bits, inst);
}

}  // namespace mpact::sim::riscv
