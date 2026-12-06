# Using NCSA Delta's H200s — a step-by-step guide for the team

This assumes you have never used a cluster before. Follow it in order the first time; afterwards,
the **Daily workflow** section at the bottom is all you need.

---

## 0. How Delta is organized

Delta is a shared supercomputer. You never SSH straight onto a GPU. Instead:

```
your laptop ──ssh──▶ LOGIN NODE ──Slurm──▶ COMPUTE NODE with H200s
                     (no GPU; edit,          (GPU; run your code)
                      git, compile)
```

- **Login nodes** (`login.delta.ncsa.illinois.edu`) are shared by everyone. Use them for editing, `git`,
  and compiling. There is no GPU there, and you're limited to 16 cores and ~37 GB RAM. Don't run long
  or heavy jobs on them.
- **Compute nodes** have the GPUs. You ask for one through **Slurm**, the job scheduler. Slurm puts your
  request in a queue and gives you the GPU when one is free.
- **Partition**: the queue you submit to. Ours:

  | Partition | What it's for | Max time | Cost |
  |---|---|---|---|
  | `gpuH200x8-interactive` | A shell on a GPU node for debugging/quick tests | 1 hour | 6× |
  | `gpuH200x8` | Batch jobs (scripts that run unattended) | 48 hours | 3× |

  Each H200 node has 8 GPUs, 96 CPU cores and 2 TB RAM. **We only ever need 1 GPU**, so always ask for 1:
  you're charged for what you request, and smaller requests start sooner.
- **Allocation / account**: the course's bucket of GPU-hours. Every job must name it with
  `--account=...`. You find its name with the `accounts` command (step 3).
- You can have only **one** interactive job at a time.

---

## 1. Prerequisites (one-time)

1. **NCSA username + password.** For Illinois students this is usually your netid. If you came in through
   ACCESS, your NCSA username is listed under "Resource Provider Site Usernames" at the bottom of your
   ACCESS profile. If you've never set an NCSA password, set it at https://identity.ncsa.illinois.edu.
2. **NCSA Duo** (2-factor). This is *separate* from the Illinois campus Duo. Enroll via
   https://identity.ncsa.illinois.edu (the "Duo" / MFA section) and install the Duo Mobile app.
3. **Be added to the course's Delta allocation.** The instructor or TA does this. If `accounts` (step 3)
   shows no GPU project, email them.

---

## 2. First login

On your laptop, in a terminal:

```bash
ssh <netid>@login.delta.ncsa.illinois.edu
```

1. If it asks about an unknown host key, type `yes`. A warning about "post-quantum key exchange" is
   harmless; ignore it.
2. **Password**: type your NCSA password. *Nothing appears while you type.* That's normal. Press Enter.
3. **Duo**: it says `Enter a passcode:`. Open Duo Mobile, tap the **NCSA** entry (not the Illinois/campus
   one) to show its code, and type that. Codes expire after ~30 s; if you get `Incorrect passcode`, wait
   for a fresh one and try again.
4. You'll see the DELTA banner and a prompt like `[netid@dt-login01 ~]$`. You're in.

If login keeps failing, try:
```bash
ssh -o PreferredAuthentications=keyboard-interactive,password <netid>@login.delta.ncsa.illinois.edu
```

SSH keys **do not work** on Delta. You'll always need password + Duo. Step 4 makes that a once-a-day thing.

---

## 3. Look around (on the login node)

```bash
accounts          # your allocations
quota             # disk usage
nvidia-smi        # fails on login nodes ("couldn't communicate with the NVIDIA driver"): no GPU here. Expected.
```

`accounts` shows something like:

```
Account                        Balance(Hours)   Deposited(Hours)  Project
*<account> (netid)                    10                10  Sub-Allocation
```

`<account>` is the course allocation; our scripts already use it. **The Balance column is your
personal GPU budget, and it is small. Read the next section before running anything on a GPU.**

### Your GPU budget

Each of us has a **10-hour** sub-allocation. Those are *charged* hours, i.e. real time × the partition's
charge factor, for 1 GPU:

| What you run | Charge | 1 allocation hour buys | All 10 hours buy |
|---|---|---|---|
| Batch job (`sbatch`, `gpuH200x8`) | 3× | 20 min of H200 | ~3.3 h |
| Interactive shell (`gpuH200x8-interactive`) | 6× | 10 min of H200 | ~1.7 h |
| Anything on the login node (editing, git, **compiling**) | free | — | — |

You're charged for the time the job actually runs, not the `--time` you asked for. So:
- **Compile on the login node**, never inside a GPU job.
- **Use `sbatch`, not interactive shells**, for anything you can script. It's half the price, and the
  job ends by itself so nothing sits idle.
- If you do open an interactive shell, `exit` the moment you're done.
- Check what's left with `accounts` before and after each job.

**Where to put files:**

| Path | Size | Use it for |
|---|---|---|
| `/u/<netid>` (home, `~`) | 100 GB, backed up 14 days | The repo, scripts, small results |
| `/work/hdd/<project>/<netid>` | large, **no backups** | Big build dirs, traces, model weights |
| `/projects/<project>` | shared, **no backups** | Anything the whole team needs |

Our scripts put build output in `/work/hdd/<project>/<netid>/cs598` (falling back to `~/cs598-scratch`).

---

## 4. Stop typing your password every time (laptop, one-time)

SSH "connection sharing" lets later `ssh`/`scp`/VS Code connections reuse your first logged-in
connection, so you only do password + Duo once every few hours.

**Do this on your laptop, not on Delta.** Type `exit` to leave Delta first, or open a new terminal tab.
Your prompt should show your laptop's name (e.g. `you@Your-MacBook ~ %`), not `[netid@dt-login01 ~]$`.

On your **laptop**, open `~/.ssh/config` in a text editor (for example `open -e ~/.ssh/config` on a Mac;
if it says the file doesn't exist, run `mkdir -p ~/.ssh && touch ~/.ssh/config` first) and add:

```
Host delta
    HostName login.delta.ncsa.illinois.edu
    User <netid>
    ControlMaster auto
    ControlPath ~/.ssh/cm-%r@%h:%p
    ControlPersist 8h
    ServerAliveInterval 60
```

Now:

```bash
ssh delta              # password + Duo, once
# in another terminal tab:
ssh delta              # logs straight in, no prompts
scp file.txt delta:~/  # also no prompts
ssh -O exit delta      # close the shared connection when you're done for the day
```

Bonus: the shared connection always lands on the *same* login node, which matters for `tmux` (step 7).

---

## 5. Get the code and build it (login node)

```bash
cd ~
git clone https://github.com/<netid>/skip-vote.git
cd cs598-skip-vote
```

The repo is private, so `git clone` will ask for your GitHub username and a **personal access token**
(not your GitHub password). Make one at https://github.com/settings/tokens → "Generate new token
(classic)", tick `repo`, and paste it at the password prompt. To avoid pasting it every time:
`git config --global credential.helper store` (this saves it in plain text in `~/.git-credentials`;
only do this on Delta, where your home directory is private).

Build the two baseline variants:

```bash
scripts/delta/build.sh paper
```

What this does: loads the CUDA and CMake modules (`scripts/delta/env.sh`), then compiles NVIDIA's XQA
kernel and its test program six times, in the same configuration the BLASST paper benchmarked
(64 query / 4 KV heads): BF16 and FP8 KV cache, each with skip-softmax off, on, and on with skip counters.
Variant names look like `paper_fp8_skipD3`; `scripts/delta/build.sh` explains the naming. The executables end up at
`~/cs598-scratch/build/<variant>/unitTests`. The first build downloads googletest/eigen and takes a few
minutes.

**If `module load` fails**: run `module avail cuda` and `module avail cmake`, then fix the `module load`
line in `scripts/delta/env.sh` to use a name that exists (e.g. `cuda/12.8`). Commit the fix so the team
gets it.

---

## 6. First GPU run: the smoke test (batch job)

From the repo directory on the login node, after building:

```bash
sbatch scripts/delta/smoke.sbatch
squeue -u $USER          # PD = waiting in line, R = running. Repeat until it's gone from the list.
cat cs598-smoke-*.out    # the results
```

This checks the kernel's output against a reference implementation on small shapes (lines ending in
`OK ]` mean pass, `FAILED` means fail), then times the paper's zero-sparsity point (batch 64, 16K tokens) three times per variant. It prints how many seconds each step took,
which tells us how big a sweep we can afford. It costs at most 1 allocation hour, usually less.

## 6b. Interactive GPU shell (only when you must poke around by hand)

Interactive shells cost twice as much as batch jobs. Use them only for debugging that needs you typing.

```bash
scripts/delta/interactive.sh 15      # asks Slurm for 1 H200 for 15 minutes
```

This runs `srun ... --partition=gpuH200x8-interactive --gpus-per-node=1 --pty bash`. You'll see
`srun: job 1234567 queued and waiting for resources`, and then your prompt changes to a GPU node name
like `[netid@gpub???]`. That can take seconds or many minutes depending on the queue.

Now you're on a GPU node:

```bash
nvidia-smi                                   # should show one H200
source scripts/delta/env.sh                  # loads modules, sets $BUILD_ROOT
XQA_BS=4 XQA_SEQ=1024 XQA_REFCHECK=1 $BUILD_ROOT/paper_fp8_skipD3/unitTests --gtest_filter=Perf.sweep   # correctness
XQA_BS=64 XQA_SEQ=16384 $BUILD_ROOT/paper_fp8_skipD3/unitTests --gtest_filter=Perf.sweep  # one timing
XQA_BS=64 XQA_SEQ=16384 $BUILD_ROOT/paper_fp8_noskip/unitTests --gtest_filter=Perf.sweep  # compare
exit                                         # give the GPU back. You're charged until you exit.
```

The timing line looks like `dramSolRatio: 71.2% (0.123 ms, ...)`: the kernel took 0.123 ms and reached
71% of the H200's peak memory bandwidth.

---

## 7. Long runs: batch jobs

For anything longer than a few minutes, submit a script instead of sitting in an interactive shell.
It's half the price, can run up to 48h, and keeps running after you log off.

```bash
sbatch scripts/delta/sweep.sbatch paper_fp8_noskip paper_fp8_skipD3   # build them on the login node first
```

The default sweep is 4 batch sizes × 3 lengths × 5 repeats per variant, with a 45-minute limit
(≤ 2.25 allocation hours). Shrink it with e.g. `BS="1 32" SEQ="16384" REPS=3 sbatch ...` if the smoke test
showed points are slow.

Slurm prints `Submitted batch job 1234567`. Then:

```bash
squeue -u $USER                 # your jobs. ST column: PD = waiting, R = running
scontrol show job 1234567       # details, including the "Reason" a job is still waiting
tail -f cs598-sweep-1234567.out # follow its output live (Ctrl-C stops following, not the job)
scancel 1234567                 # kill it
sacct -j 1234567 --format=JobID,State,Elapsed,MaxRSS   # after it finishes
```

Results go to `results/raw/<timestamp>-<node>/`. Turn them into a CSV with
`python3 analysis/parse_sweep.py results/raw/<that dir>`, then commit and push.

**tmux** keeps a terminal alive on the login node after you disconnect (handy for long builds):
`tmux new -s work`, detach with `Ctrl-b d`, reattach with `tmux attach -t work`. tmux lives on one
specific login node (the prompt shows which, e.g. `dt-login02`). Reconnect to that node with
`ssh <netid>@dt-login02.delta.ncsa.illinois.edu`, not the round-robin name.

---

## 8. Editing code comfortably

- **VS Code Remote-SSH** (recommended): install the "Remote - SSH" extension, then "Connect to Host…" →
  `delta`. With step 4 set up, it reuses your shared connection. Note this puts you on the *login node*:
  edit and compile there, then use a terminal to run `interactive.sh` for GPU work.
- **Open OnDemand**: https://openondemand.delta.ncsa.illinois.edu has a browser shell, VS Code
  (Code Server), and Jupyter, with no SSH setup needed.
- Or edit locally and `git push`/`git pull`. The repo is the source of truth either way.

---

## 9. Etiquette and cost

- We each have only **10 allocation hours** (see §3). The interactive partition costs **6×**: exit as soon
  as you're done; don't leave a GPU shell idle.
- Always ask for **1 GPU** (`--gpus-per-node=1`), never the whole node.
- Builds on the login node: fine (`JOBS=16` max, which is the default). Running kernels there: impossible
  (no GPU) and not allowed anyway.
- Don't commit big files (`.ncu-rep`, `.nsys-rep`, build dirs). `.gitignore` already blocks most.

---

## 10. Troubleshooting

| Symptom | Fix |
|---|---|
| `Permission denied` at login | Wrong NCSA password, or Duo not enrolled at identity.ncsa.illinois.edu |
| No Duo menu / push never arrives | Type the 6-digit passcode from the Duo app instead of `1` |
| `srun: error: Invalid account` | Your sub-allocation isn't `<account>`. Check `accounts` and `export ACCOUNT=<yours>` |
| `touch: cannot touch '/u/<netid>/.ssh/config'` | You're on Delta. The SSH config goes on your **laptop** (§4) |
| Job rejected for insufficient balance | Out of GPU hours. Ask the TA, or use a teammate's sub-allocation |
| Job stuck in `PD` | Normal when the queue is busy. `squeue -u $USER` "NODELIST(REASON)" says why. Interactive H200s are scarce at peak hours; use `sbatch` |
| `nvcc: command not found` | You didn't `source scripts/delta/env.sh` in this shell |
| `no kernel image is available` | Built for the wrong GPU. Our build targets `90a` (Hopper), so make sure you're on an H200 node |
| `Disk quota exceeded` | `quota`; move build dirs: `export SCRATCH_ROOT=/work/hdd/<project>/$USER/cs598` |
| `ControlPath ... too long` / stuck shared connection | `ssh -O exit delta`, or delete `~/.ssh/cm-*` |

Official docs: https://docs.ncsa.illinois.edu/systems/delta/en/latest/ ; help: help@ncsa.illinois.edu.

---

## Daily workflow (cheat sheet)

```bash
ssh delta                                   # password + Duo once
cd ~/cs598-skip-vote && git pull
scripts/delta/build.sh paper                # after kernel changes
sbatch scripts/delta/smoke.sbatch           # correctness + quick timing (batch: cheap)
sbatch scripts/delta/sweep.sbatch paper_fp8_noskip paper_fp8_skipD3   # real sweep
accounts                                    # hours left
squeue -u $USER
git add results/raw/<run> && git commit -m "..." && git push
```
