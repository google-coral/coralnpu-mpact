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

#ifndef SIM_SCOPED_SIGINT_GUARD_H_
#define SIM_SCOPED_SIGINT_GUARD_H_

#include <signal.h>
#include <unistd.h>

#include <atomic>
#include <cstddef>
#include <thread>  // NOLINT(build/c++11): exported binary cannot depend on internal thread library.

#include "absl/functional/any_invocable.h"

namespace coralnpu::sim {

class ScopedSigintGuard;

namespace internal {

// Syscall hooks used for testing OS error-handling paths. Callers should start
// from `DefaultSigintSyscalls()` and override only the syscalls under test.
struct SigintSyscalls {
  int (*pipe)(int fds[2]) = nullptr;
  int (*fcntl_get)(int fd, int cmd) = nullptr;
  int (*fcntl_set)(int fd, int cmd, int arg) = nullptr;
  ssize_t (*read)(int fd, void* buf, size_t count) = nullptr;
  ssize_t (*write)(int fd, const void* buf, size_t count) = nullptr;
  int (*sigaction)(int signum, const struct sigaction* act,
                   struct sigaction* oldact) = nullptr;
};

// Returns the default POSIX syscall table.
SigintSyscalls DefaultSigintSyscalls();

// Constructs a `ScopedSigintGuard` using custom `syscalls` for testing.
ScopedSigintGuard MakeScopedSigintGuardForTesting(
    absl::AnyInvocable<void()> on_sigint, const SigintSyscalls& syscalls);

}  // namespace internal

// Installs an async-signal-safe SIGINT handler for its lifetime and runs
// `on_sigint` on a dedicated watcher thread whenever SIGINT is received.
//
// At most one `ScopedSigintGuard` may be active in a process at a time. Callers
// must ensure any state captured by `on_sigint` outlives this guard, whose
// destructor restores the previous handler and joins the watcher thread.
class ScopedSigintGuard {
 public:
  explicit ScopedSigintGuard(absl::AnyInvocable<void()> on_sigint);
  ScopedSigintGuard(const ScopedSigintGuard&) = delete;
  ScopedSigintGuard& operator=(const ScopedSigintGuard&) = delete;
  ~ScopedSigintGuard();

 private:
  friend ScopedSigintGuard internal::MakeScopedSigintGuardForTesting(
      absl::AnyInvocable<void()> on_sigint,
      const internal::SigintSyscalls& syscalls);

  ScopedSigintGuard(absl::AnyInvocable<void()> on_sigint,
                    const internal::SigintSyscalls& syscalls);

  // Unpublishes the process-wide SIGINT write FD, optionally restores
  // `prev_action_`, drains in-flight `SimSigintHandler` calls, stops the
  // watcher thread and closes pipes, and releases the process-wide guard slot.
  void DrainAndShutdown(bool restore_prev_action);

  // Signals the watcher thread to exit, joins it, and closes the wakeup pipe.
  void ShutdownWatcher();

  absl::AnyInvocable<void()> on_sigint_;
  ssize_t (*read_fn_)(int fd, void* buf, size_t count);
  int (*sigaction_fn_)(int signum, const struct sigaction* act,
                       struct sigaction* oldact);
  struct sigaction prev_action_{};
  bool installed_ = false;
  int read_fd_ = -1;
  int write_fd_ = -1;
  std::atomic<bool> stop_requested_{false};
  std::thread watcher_;
};

}  // namespace coralnpu::sim

#endif  // SIM_SCOPED_SIGINT_GUARD_H_
