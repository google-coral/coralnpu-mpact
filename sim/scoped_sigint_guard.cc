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

#include "sim/scoped_sigint_guard.h"

#include <fcntl.h>
#include <signal.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <thread>  // NOLINT(build/c++11): exported binary cannot depend on internal thread library.
#include <utility>

#include "absl/functional/any_invocable.h"
#include "absl/log/log.h"

namespace coralnpu::sim {
namespace {

constexpr char kShutdownByte = 0;
constexpr char kInterruptByte = 1;
constexpr int kNoActiveWriteFd = -1;
constexpr int kShuttingDownWriteFd = -2;

using WriteFn = ssize_t (*)(int fd, const void* buf, size_t count);

ssize_t DefaultWrite(int fd, const void* buf, size_t count) {
  return ::write(fd, buf, count);
}

// Write end of the wakeup self-pipe read by the active watcher thread,
// `kNoActiveWriteFd` when idle, or `kShuttingDownWriteFd` while claiming the
// guard slot or draining handlers on teardown.
constinit std::atomic<int> sigint_write_fd{kNoActiveWriteFd};
constinit std::atomic<int> active_sigint_handlers{0};
constinit std::atomic<WriteFn> sigint_write_fn{&DefaultWrite};
static_assert(std::atomic<int>::is_always_lock_free);
static_assert(std::atomic<WriteFn>::is_always_lock_free);

// Async-signal-safe handler that wakes the watcher thread over
// `sigint_write_fd`.
void SimSigintHandler(int /*arg*/) {
  const int saved_errno = errno;
  // Ensure `active_sigint_handlers` increment is visible before reading
  // `sigint_write_fd` so teardown never closes `write_fd_` mid-write.
  active_sigint_handlers.fetch_add(1, std::memory_order_seq_cst);
  const int fd = sigint_write_fd.load(std::memory_order_seq_cst);
  if (fd >= 0) {
    const WriteFn write_fn = sigint_write_fn.load(std::memory_order_acquire);
    // Best-effort wakeup in an async-signal-safe context; errors cannot be
    // handled safely here.
    (void)write_fn(fd, &kInterruptByte, 1);
  }
  active_sigint_handlers.fetch_sub(1, std::memory_order_release);
  errno = saved_errno;
}

int DefaultPipe(int fds[2]) { return ::pipe(fds); }

int DefaultFcntlGet(int fd, int cmd) { return ::fcntl(fd, cmd); }

int DefaultFcntlSet(int fd, int cmd, int arg) { return ::fcntl(fd, cmd, arg); }

ssize_t DefaultRead(int fd, void* buf, size_t count) {
  return ::read(fd, buf, count);
}

int DefaultSigaction(int signum, const struct sigaction* act,
                     struct sigaction* oldact) {
  return ::sigaction(signum, act, oldact);
}

// Applies `flag` onto POSIX file descriptor `fd` via `syscalls`.
bool SetFdFlag(const internal::SigintSyscalls& syscalls, int fd, int get_cmd,
               int set_cmd, int flag) {
  const int current = syscalls.fcntl_get(fd, get_cmd);
  return current >= 0 && syscalls.fcntl_set(fd, set_cmd, current | flag) == 0;
}

// Blocks SIGINT on the calling thread while in scope and restores the prior
// signal mask on destruction.
class ScopedSigintBlock {
 public:
  ScopedSigintBlock() {
    sigset_t sigint_set;
    sigemptyset(&sigint_set);
    sigaddset(&sigint_set, SIGINT);
    masked_ = pthread_sigmask(SIG_BLOCK, &sigint_set, &prev_mask_) == 0;
  }

  ScopedSigintBlock(const ScopedSigintBlock&) = delete;
  ScopedSigintBlock& operator=(const ScopedSigintBlock&) = delete;

  ~ScopedSigintBlock() {
    if (masked_) {
      pthread_sigmask(SIG_SETMASK, &prev_mask_, nullptr);
    }
  }

 private:
  sigset_t prev_mask_{};
  bool masked_ = false;
};

}  // namespace

namespace internal {

SigintSyscalls DefaultSigintSyscalls() {
  return {
      .pipe = &DefaultPipe,
      .fcntl_get = &DefaultFcntlGet,
      .fcntl_set = &DefaultFcntlSet,
      .read = &DefaultRead,
      .write = &DefaultWrite,
      .sigaction = &DefaultSigaction,
  };
}

ScopedSigintGuard MakeScopedSigintGuardForTesting(
    absl::AnyInvocable<void()> on_sigint, const SigintSyscalls& syscalls) {
  return ScopedSigintGuard(std::move(on_sigint), syscalls);
}

}  // namespace internal

ScopedSigintGuard::ScopedSigintGuard(absl::AnyInvocable<void()> on_sigint)
    : ScopedSigintGuard(std::move(on_sigint),
                        internal::DefaultSigintSyscalls()) {}

ScopedSigintGuard::ScopedSigintGuard(absl::AnyInvocable<void()> on_sigint,
                                     const internal::SigintSyscalls& syscalls)
    : on_sigint_(std::move(on_sigint)),
      read_fn_(syscalls.read),
      sigaction_fn_(syscalls.sigaction) {
  int pipe_fds[2] = {-1, -1};
  if (syscalls.pipe(pipe_fds) != 0) {
    LOG(ERROR) << "Failed to create SIGINT notification pipe.";
    return;
  }
  if (!SetFdFlag(syscalls, pipe_fds[0], F_GETFD, F_SETFD, FD_CLOEXEC) ||
      !SetFdFlag(syscalls, pipe_fds[1], F_GETFD, F_SETFD, FD_CLOEXEC) ||
      !SetFdFlag(syscalls, pipe_fds[1], F_GETFL, F_SETFL, O_NONBLOCK)) {
    LOG(ERROR) << "Failed to configure SIGINT notification pipe.";
    close(pipe_fds[0]);
    close(pipe_fds[1]);
    return;
  }

  // Claim the process-wide SIGINT slot with a negative sentinel before storing
  // `sigint_write_fn` or spawning `watcher_`.
  const ScopedSigintBlock sigint_block;
  int expected = kNoActiveWriteFd;
  if (!sigint_write_fd.compare_exchange_strong(expected, kShuttingDownWriteFd,
                                               std::memory_order_acq_rel)) {
    LOG(ERROR) << "A ScopedSigintGuard is already active in this process.";
    close(pipe_fds[0]);
    close(pipe_fds[1]);
    return;
  }
  sigint_write_fn.store(syscalls.write, std::memory_order_release);

  read_fd_ = pipe_fds[0];
  write_fd_ = pipe_fds[1];

  // Watcher inherits the blocked SIGINT mask from `sigint_block`, preventing
  // SimSigintHandler from running on the watcher thread during teardown.
  watcher_ = std::thread([this]() {
    while (!stop_requested_.load(std::memory_order_acquire)) {
      char byte = 0;
      const ssize_t bytes_read = read_fn_(read_fd_, &byte, 1);
      if (bytes_read < 0) {
        if (errno == EINTR) continue;
        break;
      }
      // NOMUTANTS(LCR): ShutdownWatcher sets stop_requested_ before writing
      // kShutdownByte, and pipe EOF only occurs on external FD closure.
      if (bytes_read == 0 || byte == kShutdownByte) break;
      if (byte == kInterruptByte &&
          !stop_requested_.load(std::memory_order_acquire) && on_sigint_) {
        on_sigint_();
      }
    }
  });

  // Publish `pipe_fds[1]` only after `sigint_write_fn` and `watcher_` are
  // initialized, right before installing the SIGINT handler.
  sigint_write_fd.store(pipe_fds[1], std::memory_order_release);

  struct sigaction sa{};
  // NOMUTANTS(SBR): `sa{}` zero-initializes `sa_mask` on Linux, while
  // `sigemptyset` preserves strict POSIX initialization portability.
  sigemptyset(&sa.sa_mask);
  sigaddset(&sa.sa_mask, SIGINT);
  sa.sa_handler = &SimSigintHandler;
  installed_ = sigaction_fn_(SIGINT, &sa, &prev_action_) == 0;
  if (!installed_) {
    LOG(ERROR) << "Failed to install SIGINT handler.";
    DrainAndShutdown(/*restore_prev_action=*/false);
  }
}

ScopedSigintGuard::~ScopedSigintGuard() {
  if (installed_) {
    const ScopedSigintBlock sigint_block;
    DrainAndShutdown(/*restore_prev_action=*/true);
  }
}

void ScopedSigintGuard::DrainAndShutdown(bool restore_prev_action) {
  // Stop new signals from using `write_fd_`, optionally restore
  // `prev_action_`, then wait for any already-entered handlers before closing
  // pipes and releasing the guard slot.
  sigint_write_fd.store(kShuttingDownWriteFd, std::memory_order_seq_cst);
  if (restore_prev_action) {
    sigaction_fn_(SIGINT, &prev_action_, nullptr);
  }
  while (active_sigint_handlers.load(std::memory_order_seq_cst) != 0) {
    // NOMUTANTS(SBR): Scheduling hint while waiting for active handlers.
    std::this_thread::yield();
  }
  ShutdownWatcher();
  sigint_write_fd.store(kNoActiveWriteFd, std::memory_order_release);
}

void ScopedSigintGuard::ShutdownWatcher() {
  stop_requested_.store(true, std::memory_order_release);
  if (write_fd_ >= 0) {
    // Best-effort wakeup during teardown; errors cannot be propagated here.
    (void)::write(write_fd_, &kShutdownByte, 1);
  }
  if (watcher_.joinable()) {
    watcher_.join();
  }
  if (read_fd_ >= 0) {
    close(read_fd_);
    read_fd_ = -1;
  }
  if (write_fd_ >= 0) {
    close(write_fd_);
    write_fd_ = -1;
  }
}

}  // namespace coralnpu::sim
