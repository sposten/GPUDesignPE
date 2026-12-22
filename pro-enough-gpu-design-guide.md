# The "Pro Enough" Guide to Modern GPU Design

**By Sam Posten, ProEnough LLC** · [proenough.com](https://proenough.com) · Edition 1.0 (December 2026) · Free under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

Welcome! There's a good chance the most powerful computer you own is not the one you think about. It's the graphics processor sitting next to the CPU, drawing every pixel you see, and increasingly doing the matrix math behind every AI feature you use. Most people who program GPUs treat them as a magic "go faster" box. Then one day the box doesn't go faster, and there's no mental model to fall back on.

This guide opens the box. It's about how GPUs are **built and why they're built that way**: how one instruction drives dozens of threads, why the register file is bigger than the cache, what a ray-tracing unit does, why AI chips are wrapped in stacks of memory, and why a chip the size of a postage stamp is so hard to manufacture. It is **not a buying guide**. No benchmarks to crown a winner, no "best card for your money."

You don't need to be a chip architect to profit from this. You need to be **Pro Enough**: able to look at a block diagram and say what each block is for, read a spec sheet with healthy suspicion, predict roughly how fast a kernel *should* run, and explain why it doesn't. If you end up designing hardware for a living, this is your map of the territory. If you just write shaders or train models, it's the reason your code is slow.

The guide has five parts. **Part 1** covers why GPUs exist and the big idea of running threads in lockstep. **Part 2** goes inside the shader core: schedulers, registers, caches, memory and the roofline model. **Part 3** tours the specialists: rasterizers, texture units, tiles, ray tracing and matrix engines. **Part 4** is the hands-on project, **"Build PebbleGPU"**: you'll study and run a small GPU simulator written in Python, feed it real kernels, explain its cycle counts, then run the same experiments on a real GPU with Metal and see the same shapes appear. **Part 5** zooms out to drivers, compilers, chiplets, manufacturing and the vendors' published designs, and ends with a playbook for slow or wrong GPU code.

**Prerequisites:** you can read simple code. Python helps for Part 4, and a little C helps everywhere (*The "Pro Enough" Guide to C* has you covered). You don't need graphics or electronics experience.

*Last updated: December 2026. The principles here change slowly, but products, driver versions and number formats change every year, so check vendor documents before relying on any specific figure.*

---

## Part 1: Why GPUs Exist

### 1. Why Learn How a GPU Is Built? (And the 90-Second History Lesson)

#### Why It's Worth Your Time

A CPU forgives you. Write mediocre code and its branch predictors, big caches and out-of-order machinery will quietly cover for you. A GPU does much less of that. It gives you enormous raw throughput and then expects your code to fit its shape. The gap between a kernel that fits and one that doesn't is routinely a factor of ten, and nothing in the source code looks wrong.

Knowing the hardware pays off in three ways:

- **You can predict.** Before writing a kernel, you can estimate whether it will be limited by math or by memory, and skip the optimizations that can't help.
- **You can debug performance.** A profiler that says "low occupancy" or "L1 stall" is only useful if you know what those are.
- **You can follow the field.** Nearly every new feature, from mesh shaders to 4-bit math, is an answer to a hardware bottleneck. Know the bottleneck and the feature makes sense.

#### The 90-Second Origin Story

1. **The 1980s and 1990s: fixed function.** Drawing 3D means doing the same arithmetic to a huge number of vertices and pixels. Workstation makers put that arithmetic in dedicated chips, and in the mid-1990s consumer add-in cards such as 3dfx's Voodoo brought it to PCs. These chips weren't programmable. You set options and fed them triangles.
2. **1999: the name.** NVIDIA marketed the GeForce 256 as a "GPU," with transform and lighting moved from the CPU onto the graphics chip.
3. **2001 onward: shaders.** Artists wanted effects that no menu of options could cover. So chips began to run tiny programs, called **shaders**, per vertex and then per pixel.
4. **2005–2006: unified shaders.** Early chips had separate hardware for vertex and pixel shaders, and one kind sat idle whenever the other was swamped. The Xbox 360's graphics chip and then NVIDIA's G80 used a single pool of processors for both. That pool is the ancestor of every core in this guide.
5. **2007: general-purpose computing.** NVIDIA's CUDA let people program that pool in a C-like language without pretending their data was a picture. The field was called **GPGPU**, for general-purpose computing on GPUs.
6. **2012 onward: deep learning.** AlexNet, a neural network trained on two gaming GPUs, won an image-recognition contest by a wide margin. Neural networks are mostly matrix multiplication, so GPUs grew matrix engines (NVIDIA's Volta added Tensor Cores in 2017).
7. **2018 onward: ray tracing and neural rendering.** Dedicated ray-tracing units arrived in consumer chips, along with AI that fills in pixels the GPU never computed.

Notice the rhythm. Fixed-function hardware becomes programmable, then new fixed-function blocks appear beside it for the next expensive job.

```mermaid
flowchart TD
    subgraph R1[" "]
        direction LR
        A["1990s: fixed function"] --> B["2001: programmable shaders"] --> C["2006: unified cores"] --> D["2007: general compute"]
    end
    subgraph R2[" "]
        direction LR
        E["2017: matrix engines"] --> F["2018: ray tracing units"] --> G["Today: neural rendering"]
    end
    R1 --> R2
```

> **Try It Yourself (3 mins):** Find out what GPU is in the machine you're using. On a Mac, open the Apple menu and choose About This Mac. On Windows, open Task Manager's Performance tab. On Linux, run `lspci | grep -i -E 'vga|3d|display'`. Write the name down. You'll look up its published numbers in Section 6.

### 2. Latency vs. Throughput: Two Ways to Be Fast

This is the most important idea in the guide, and it takes one paragraph. **Latency** is how long one job takes. **Throughput** is how many jobs finish per second. A sports car has great latency: one passenger, across town, quickly. A bus has great throughput: it's slower, but it moves fifty people per trip. Neither is "faster" until you say how many people need to move.

A CPU core is the sports car. It is built to finish *one* thread's next instruction as soon as possible, because most software is a chain of decisions where each step waits for the last. So a CPU core spends most of its transistors on *not waiting*: guessing branches, running instructions out of order, and keeping large caches close by.

A GPU is a fleet of buses. Its original job was a screen with millions of pixels, each computed independently, with one deadline for the whole frame. Nobody cares when pixel number 4,017 finishes. They care when the last one does. So a GPU spends its transistors on arithmetic units and the bandwidth to feed them, and handles waiting in a completely different way: **when one group of threads stalls, run another.**

| | CPU core | GPU core |
| :--- | :--- | :--- |
| Optimized for | One thread finishing soon | Thousands of threads finishing overall |
| Handles a slow memory load by | Avoiding it (big caches, prediction, reordering) | Switching to other threads while it waits |
| Threads resident per core | One or two | Hundreds to thousands |
| Control logic per arithmetic unit | A lot | Very little |
| Hates | Unpredictable branches, cache misses | Too little parallel work, divergent branches |

#### When the Bus Loses

Suppose a CPU core finishes one task in 1 microsecond, while a GPU takes 50 microseconds for a task but runs 10,000 at once. For one task, the CPU wins by 50 times. For a million tasks, the CPU core needs 1 second and the GPU needs 100 batches of 50 microseconds, which is 5 milliseconds. The crossover is at only 50 tasks.

Those numbers are invented to make the arithmetic easy, but the shape is real, and it explains a very common beginner's surprise: moving a small problem to the GPU makes it slower. There's a fixed cost to send work over, and not enough passengers to fill the bus.

#### Amdahl's Reality Check

If only part of your program is parallel, the serial part sets a hard limit. With a fraction $p$ of the run time made $s$ times faster, the total speedup is

$$ S = \frac{1}{(1-p) + p/s} $$

Make 90% of a program infinitely fast and the whole thing speeds up only 10 times, because the last 10% didn't move. This is **Amdahl's law**, and it's why real systems pair a GPU with a good CPU.

> **Try It Yourself (5 mins):** A program spends 95% of its time in a loop you can move to the GPU, where that loop runs 40 times faster. What's the total speedup? What would it be if the GPU were infinitely fast? Which would help more now: a faster GPU, or cutting the remaining 5% in half?

### 3. SIMD, SIMT, Warps and Waves

If thousands of threads all run the same program, giving each one its own instruction fetcher and decoder is a waste. It would be like hiring a conductor for every violinist. So GPUs share: one instruction is fetched and decoded once, then executed by many arithmetic units at the same time, each on its own data. The general idea is **SIMD**: Single Instruction, Multiple Data.

CPUs have SIMD too, as vector instructions. The difference is who does the bookkeeping. On a CPU, you (or a compiler) must pack eight numbers into a vector and say "add these vectors." On a GPU, you write a program for **one thread**, as if it were alone:

```c
// What you write: the story of a single thread.
c[id] = a[id] + b[id];
```

The hardware then gathers threads into fixed-size groups and runs each group in lockstep. NVIDIA named this style **SIMT**: Single Instruction, Multiple Threads. Each thread has its own registers and its own ID and may take its own path through the code. The grouping is mostly hidden from correctness, but never from performance.

The size of that group is one of the most important numbers about any GPU:

| Vendor | Name for the group | Threads in it |
| :--- | :--- | :--- |
| NVIDIA | Warp | 32 |
| AMD (RDNA family) | Wavefront, or wave | 32 natively, with a 64-thread mode |
| Intel (Xe2) | Sub-group, on a hardware thread | 16 or 32 |
| Apple | SIMD-group | 32 (as Metal reports on the M5 Max used in Part 4) |
| Qualcomm (Adreno X2) | Wave | 64 (some modes on earlier parts used 128) |

This guide says **warp** for the group and **lane** for one thread's position in it. A warp of 32 threads has lanes 0 to 31.

#### The Rosetta Stone

Every vendor renamed everything, which makes documentation needlessly hard. Keep this table handy. The entries are close matches, not exact ones.

| This guide says | NVIDIA / CUDA | AMD / HIP | Apple / Metal | Khronos (Vulkan, OpenCL, SYCL) |
| :--- | :--- | :--- | :--- | :--- |
| Thread | Thread | Work-item | Thread | Invocation / work-item |
| Warp | Warp | Wavefront | SIMD-group | Subgroup |
| Group | Thread block | Work-group | Threadgroup | Workgroup / work-group |
| Scratchpad | Shared memory | Local data share (LDS) | Threadgroup memory | Shared / local memory |
| Shader core | Streaming Multiprocessor (SM) | Compute Unit, or Workgroup Processor (WGP) | GPU core | Compute unit |

> [!CAUTION]
> **"Cores" on a spec sheet are usually lanes.** When a box says 21,760 "CUDA cores," it's counting arithmetic lanes. In CPU terms, that chip has 170 cores (its SMs), each with 128 lanes. Apple counts the other way: a "40-core GPU" has 40 shader cores. The two numbers can't be compared.

#### A Group Is Not a Warp

Two different groupings confuse everyone at first. A **warp** is what the hardware runs in lockstep. A **group** (thread block, workgroup, threadgroup) is what *you* choose: a set of threads guaranteed to run on the same core, so they can share scratchpad memory and wait for each other at a **barrier**. A group of 256 threads on a 32-wide machine is 8 warps.

> **Try It Yourself (4 mins):** You launch 1,000 threads in groups of 100 on hardware with 32-thread warps. How many warps does each group need? How many lanes in total are wasted because groups don't divide evenly by 32? What group size would you pick instead?

### 4. Divergence: What Happens at an `if`

Lockstep raises an obvious question. If 32 threads share one instruction stream, what happens when half of them want to go left and half want to go right?

The answer is wonderfully blunt: **the warp goes both ways, one after the other.** First it runs the left side with the right-going lanes switched off, then the right side with the left-going lanes switched off. A lane that's switched off still takes up its place. It just doesn't write any results. The set of on/off bits is called the **execution mask**.

![A grid of eight lanes by fourteen instructions. All lanes run the first six instructions. During the if side, lanes 3, 4 and 5 are marked off; during the else side the other five lanes are off; all lanes run again at the end.](figures/fig02_execution_mask.svg)

*Figure 1. One warp of eight lanes running an if/else, taken from the simulator in Part 4. Time runs left to right. The warp pays for both sides, and "off" cells are paid-for work that nobody gets.*

This is **branch divergence**, and it has three practical rules:

1. **Divergence only matters inside a warp.** If warp A's threads all go left and warp B's all go right, both run at full speed. Different warps are free to do different things.
2. **An `if` that everyone agrees on is nearly free.** The warp skips the side nobody took.
3. **The cost is the sum of the paths taken, not the maximum.** With a balanced if/else, you pay double. With a 20-way switch where every lane differs, you could pay for all 20.

#### Loops Diverge Too

People watch for `if` and forget `while`. If each lane loops a different number of times, the warp loops as long as its *slowest* lane. Thirty-one threads that finish after 10 trips will sit masked off while one thread does 500. For work such as ray marching or iterating to convergence, this is often the biggest loss in the program.

#### How the Hardware Keeps Track

The classic method is a **mask stack**. At an `if`, push the current mask, then narrow it to the lanes going left. At the `else`, flip to the others. At the end, pop. Nested branches just stack deeper. You'll read a working version in Section 23.

Real chips add refinements. NVIDIA GPUs since the Volta generation keep a program counter for every thread, which NVIDIA calls Independent Thread Scheduling. It allows diverged threads to take turns and even wait for one another, which old lockstep hardware could deadlock on. It doesn't make divergence free. One warp still issues one instruction at a time.

#### Predication: Sometimes Both Sides Is Fine

For tiny branches, compilers don't bother with a jump. They compute both answers and select one, a trick called **predication**. That's why `x = c ? a : b;` is no reason to panic. Worry about branches whose sides are *long* and whose condition differs between *neighboring* threads.

> **Try It Yourself (5 mins):** A warp of 32 lanes hits an `if` with a 100-instruction left side and a 20-instruction right side. How many instruction slots does the warp use if (a) all go left, (b) one lane goes left and 31 go right, (c) all go right? In case (b), what percentage of the lane-slots does useful work?

### 5. Setting Up Your Lab

Everything in Part 4 can be run on an ordinary laptop. The simulator needs Python and NumPy, nothing else. The code lives in the `code/` folder of this guide's repository, [github.com/sposten/GPUDesignPE](https://github.com/sposten/GPUDesignPE).

#### The Simulator (Any Computer)

The easiest way to run Python with a library, without disturbing the rest of your system, is `uv` (install steps at `docs.astral.sh/uv`):

```bash
git clone https://github.com/sposten/GPUDesignPE.git
cd GPUDesignPE/code/toygpu
uv run --no-project --with numpy python -m unittest     # 12 tests, all should pass
uv run --no-project --with numpy python experiments.py  # every table in Part 4
```

If you already have Python with NumPy, plain `python -m unittest` works too. If terminals are new to you, start with *The "Pro Enough" New User's Guide to Linux*.

#### The Real GPU (A Mac With Apple Silicon)

The Metal experiments are one Swift file. You need Apple's command-line developer tools (`xcode-select --install`):

```bash
cd GPUDesignPE/code/metal
xcrun swiftc -O gpubench.swift -o gpubench
./gpubench
```

The shaders are stored as a string inside the Swift program and compiled when it runs. That means you don't need the separate offline Metal compiler, which recent Xcode versions may ask you to download as an extra component.

#### No Mac? You Still Have Options

You can do the experiments in any GPU language, because the ideas carry over. With an NVIDIA card, use CUDA. With a recent AMD card, use HIP. With only a browser, WebGPU runs compute shaders on nearly anything. The Metal code is short enough to translate in an evening, and doing so is a great exercise. This guide's results were only measured on the simulator and on one Apple M5 Max, and it says so wherever they appear.

#### The Small Models

`code/models.py` holds the back-of-the-envelope calculations used in later sections: die yield, the roofline, number formats, a systolic array. It needs only the standard library. `code/rtl/` has a little hardware description for Section 38.

> **Try It Yourself (5 mins):** Clone the repository, run the unit tests, and run `python models.py` from the `code` folder. Find the line for FP8 E4M3 in the output. What's the largest number that format can hold?

### 6. Reading a Spec Sheet: The Arithmetic of Peak

Every GPU launch comes with a wall of enormous numbers. Nearly all of them come from a few multiplications you can do yourself, and knowing which ones makes you much harder to impress.

#### Peak FLOPS

A **FLOP** is one floating-point operation: an add or a multiply. **FLOPS** (with a capital S) is how many per second. GPUs are built around the **fused multiply-add**, or FMA, which computes $a \times b + c$ in one step and counts as two operations. So:

$$ \text{peak FLOPS} = \text{lanes} \times 2 \times \text{clock} $$

NVIDIA's published figures for the GeForce RTX 5090 are 21,760 lanes and a boost clock of 2.407 GHz:

$$ 21{,}760 \times 2 \times 2.407 \times 10^{9} \approx 104.8 \times 10^{12} $$

That's 104.8 teraFLOPS of 32-bit math, assuming every lane does an FMA on every cycle at boost clock. Real programs don't. Peak is a speed limit, not a speed.

#### Memory Bandwidth

$$ \text{bytes/s} = \frac{\text{bus width in bits} \times \text{data rate per pin}}{8} $$

The same card has a 512-bit bus running at 28 gigabits per second per pin: $512 \times 28 / 8 = 1{,}792$ GB/s.

#### The Ratio That Matters

Now divide one by the other. The card can do about 104,800 billion operations per second but can only fetch 1,792 billion bytes per second. That's **58 operations for every byte**, or about 234 operations for every 4-byte number loaded. If your kernel loads a number and does three things to it, the arithmetic units will be idle almost all the time.

This isn't a flaw in one product. Arithmetic has become cheap faster than moving data has, for decades, on every kind of chip. Most of the hardware in this guide, from caches and tiles to HBM and matrix engines, exists to live with that gap. Section 12 turns the ratio into a tool.

#### Traps on the Box

- **Which precision?** "TFLOPS" for 32-bit, 16-bit, 8-bit and 4-bit math can differ by large factors on the same chip. An unlabeled number is probably the lowest precision.
- **Sparse or dense?** Some AI figures assume part of the matrix is zero and can be skipped.
- **One direction or two?** Link speeds are often quoted as both directions added together.
- **Boost clock?** The clock under a long, heavy load may be lower.
- **Decimal or binary?** A terabyte per second is $10^{12}$. A "32 GB" memory is usually counted in units of $2^{30}$.
- **"Up to."** Two honest words that do a lot of work.

> **Try It Yourself (8 mins):** AMD's Radeon RX 9070 XT has a 256-bit bus with 20 gigabits per second per pin. What's its memory bandwidth? Then find your own GPU's published lane count, clock and bandwidth, and work out its operations-per-byte ratio. If the vendor doesn't publish one of them (Apple, for instance, doesn't publish GPU clocks or lane counts), write "not published." That's a real answer.

## Part 2: Inside the Shader Core

### 7. Anatomy of a Shader Core

A GPU is mostly one block, copied and pasted. NVIDIA calls it a Streaming Multiprocessor, AMD a Compute Unit or Workgroup Processor, Intel an Xe-core, and Apple a GPU core. Learn one and you can read all their diagrams. This guide says **shader core**, even when the thing it runs has nothing to do with shading.

![A block diagram. Instruction fetch feeds warp slots and a scoreboard, then a scheduler, then a large vector register file. Below are eight general ALUs, and specialist units: SFU, matrix engine, texture unit and RT unit. At the bottom is the L1 cache and scratchpad.](figures/fig03_shader_core.svg)

*Figure 2. A simplified shader core. Real cores have several schedulers and many more lanes, but these are the parts.*

Follow an instruction from top to bottom:

1. **Fetch and decode.** Instructions come from a small instruction cache. All warps running the same kernel share it, which is one reason a GPU can afford so many lanes.
2. **Warp slots.** Each resident warp has a slot holding its program counter and execution mask. The slots are what make the core *multithreaded*.
3. **Scoreboard.** It tracks which registers are still waiting for a result, so it knows which warps could issue their next instruction right now.
4. **Scheduler.** Each cycle, it picks one ready warp and issues its instruction. Bigger cores are divided into a few parts, each with its own scheduler and slice of the register file.
5. **Register file.** Operands for every lane are read at once. This is a huge amount of data per cycle, so the register file is large and banked.
6. **Execution units.** Most are plain lanes that do adds, multiplies and FMAs. Beside them sit the specialists.
7. **L1 and scratchpad.** The last stop before a request leaves the core.

#### The Specialists

- **Special function unit (SFU):** reciprocals, square roots, sines, logarithms. There are fewer of these than ordinary lanes, so a warp's worth takes several cycles.
- **Load/store unit (LSU):** turns 32 lane addresses into as few memory requests as possible.
- **Texture unit:** fetches and filters image samples (Section 16).
- **Matrix engine:** multiplies small matrices (Section 19).
- **Ray-tracing unit:** walks trees of boxes and tests triangles (Section 18).

#### A Real Example

NVIDIA's Blackwell white paper describes each SM in the GB202 chip as having 128 CUDA cores (lanes), four Tensor Cores, one RT Core, four texture units, a 256 KB register file, and 128 KB of memory split between L1 cache and scratchpad. Look at those last two. **The register file is twice as big as the L1 cache.** On a CPU, registers are a rounding error next to L1. The next two sections explain why GPUs turn that upside down.

> **Try It Yourself (5 mins):** The full GB202 chip has 192 SMs. How many megabytes of register file is that in total? How does it compare with the chip's 128 MB of L2 cache? What does the answer tell you about what the designers were worried about?

### 8. Schedulers, Scoreboards and Hiding Latency

A load from off-chip memory takes hundreds of cycles. A CPU fights that number with caches and guesswork. A GPU shrugs and runs something else. This trick is called **fine-grained hardware multithreading**, and it's the engine room of the whole design.

#### Free Context Switches

When an operating system switches threads, it saves one thread's registers to memory and loads another's. That costs thousands of cycles. A GPU core switches warps **every cycle at no cost**, because nothing moves. Every resident warp's registers are already in the register file, and its program counter is already in a slot. The scheduler just reads from a different row.

![Two timelines. With one warp resident, four warps run one after another with long waits, taking 192 cycles. With four warps resident, their waits overlap and all finish in 62 cycles.](figures/fig01_warp_timeline.svg)

*Figure 3. The same four warps of work in the simulator. Nothing got faster; the waiting just overlaps. (Memory latency is set to 40 cycles here so the picture fits.)*

#### How Many Warps Do You Need?

There's a neat rule for this, borrowed from queueing theory and called **Little's law**:

$$ \text{work in flight} = \text{throughput} \times \text{latency} $$

If a math result takes 4 cycles and you want to issue every cycle, you need 4 independent instructions in flight, so 4 warps will do. If a load takes 400 cycles and you want to start one every 8 cycles, you need 50 in flight. The same law works for a whole chip: sustaining 1,792 GB/s from a memory that takes 500 nanoseconds to answer needs about 896,000 bytes, or 7,000 cache lines of 128 bytes, in flight at every moment. (The 500 ns is a round example value.) That is why a GPU wants thousands of threads. It isn't showing off. It's filling a pipe.

#### The Scoreboard

Before issuing, the hardware must know the instruction's inputs are ready. The **scoreboard** keeps a note for each register that has a result on the way. An instruction whose sources or destination are marked must wait. Many GPUs move part of this job to the compiler: fixed-latency instructions carry a hint such as "wait 4 cycles," and only variable-latency ones like loads need hardware tracking. It saves power, and it's one reason GPU machine code looks strange when you disassemble it.

#### Who Goes Next?

When several warps are ready, some policy must choose:

- **Round-robin (RR):** take turns. It's fair and simple. But all warps tend to arrive at the same slow load at about the same time.
- **Greedy-then-oldest (GTO):** stay with one warp until it stalls, then switch to the oldest ready one. Warps spread out, and one warp's data is used before others can push it out of the cache.
- **Two-level:** keep a small active set to schedule from, and swap stalled warps out to a larger pending set.

Researchers have written stacks of papers on this. Tim Rogers, Mike O'Connor and Tor Aamodt showed in 2012 that limiting how many warps compete for the cache can matter more than the order in which they run. You'll see exactly that in Section 26. Vendors rarely document what they actually use.

> **Try It Yourself (5 mins):** On a core that issues one instruction per cycle, each warp repeats this pattern: one load that takes 200 cycles, then 9 math instructions that each take 4 cycles and depend on the previous one. Ignoring everything else, roughly how long is one warp's loop? About how many warps would keep the core busy every cycle?

### 9. Register Files and Occupancy

Registers feel free when you write code. On a GPU they're the currency everything else is priced in.

#### The Budget

A core has a fixed amount of register storage, shared by all resident warps. A shader that needs more registers per thread leaves room for fewer warps. The number of warps actually resident, usually given as a fraction of the maximum, is called **occupancy**.

AMD publishes a clear example on its GPUOpen site. On the Radeon RX 7900 XTX, each SIMD unit has 1,536 vector registers for each lane position and up to 16 wave slots. A shader that uses 120 registers in 32-wide mode fits $\lfloor 1536/120 \rfloor = 12$ waves. (The real allocator hands out registers in blocks, so exact counts can be lower.)

| Registers per thread | Waves that fit (limit 16) |
| ---: | ---: |
| 96 or fewer | 16 |
| 120 | 12 |
| 200 | 7 |

Fewer waves means less latency hiding. So adding one innocent local array to a shader can slow down a part of it that never touches the array.

#### Occupancy Isn't a Score

It's tempting to treat occupancy like a grade and chase 100%. Don't. Occupancy is *capacity to hide latency*. A kernel that does nothing but math has little latency to hide and runs at full speed with a handful of warps. More warps can even hurt, when they fight over the same cache. Low occupancy is a problem only when the profiler also says the core is sitting idle.

#### The Worst Case Used to Rule

Traditionally, a warp reserves its **peak** register count for its entire life, even if the peak happens in one rarely taken branch. Two recent designs attack that waste:

- **Apple's Dynamic Caching** (from the M3 and A17 Pro) allocates registers as the program actually uses them, and treats the on-chip memories for registers, threadgroup data, tile data and stack as a few shared caches backed by main memory.
- **AMD's RDNA 4** added a dynamic mode in which a wave starts with a small block and asks for more when it needs it. Chips and Cheese's analysis found it limited, at first, to 32-wide compute shaders, and noted a real hazard: if every wave is waiting for registers that the others hold, nobody can move. The hardware and driver need a rule to prevent that deadlock.

#### Spilling

When a shader needs more registers than the compiler is willing to give it, values are **spilled** to memory and loaded back later. A few spills in a cold path are fine. Spills in an inner loop are a disaster, since you've swapped the fastest storage on the chip for one of the slowest.

#### Why Not Just Build More?

Register files are read and written on nearly every instruction by every lane. They must be close to the lanes and heavily banked. They cost area and, worse, power. Many GPUs add a tiny **operand cache** so a value that's used again immediately doesn't need a second trip to the big file.

> [!TIP]
> **Half the bits, twice the room.** On hardware with 16-bit registers, two half-precision values fit in the space of one 32-bit value. Apple's developer talks recommend 16-bit types wherever the precision allows, partly for exactly this reason.

> **Try It Yourself (6 mins):** A core has a 256 KB register file, and warps are 32 threads wide with 4-byte registers. If 64 warps are resident, how many registers can each thread use? If your kernel needs 100 registers per thread, how many warps fit?

### 10. The Memory Hierarchy

Data lives in a ladder of storage. Each rung down is bigger, slower and more expensive in energy.

| Level | Shared by | Rough size | Notes |
| :--- | :--- | :--- | :--- |
| Registers | One thread | Hundreds of KB per core in total | Fastest; you pay in occupancy |
| Scratchpad | One group | Tens to hundreds of KB per core | You manage it; never misses |
| L1 cache | One core | Tens to hundreds of KB | Often the same storage as the scratchpad |
| L2 or last-level cache | Whole chip, or a large slice | Megabytes to hundreds of MB | Filters traffic to DRAM |
| Device memory | Whole chip | Gigabytes | GDDR, HBM or LPDDR |
| Host memory | CPU and GPU | Gigabytes | Across a link, unless memory is unified |

#### GPU Caches Have a Different Job

On a CPU, a cache exists to cut latency, and hit rates above 95% are normal. On a GPU, thousands of threads share an L1 smaller than a phone photo. Divide it up and each thread gets a few dozen bytes. There's no hope of keeping each thread's data around. So a GPU cache mostly **cuts bandwidth**: it catches data that *many* threads want at about the same time, and it merges nearby requests. Think of it less as a personal desk drawer and more as a serving counter.

#### Coalescing: Thirty-Two Loads, One Request

When a warp executes a load, the LSU looks at all 32 addresses and combines the ones that fall in the same cache line. If neighboring lanes read neighboring words, 32 four-byte loads become one or two requests. If each lane reads from a different line, that's 32 requests. The number of loads is the same, and the traffic is up to 32 times greater.

This leads to the opposite advice from CPUs. On a CPU, you want *one thread* to walk through consecutive addresses. On a GPU, you want *neighboring threads* to touch consecutive addresses at the same moment. The classic fix is to store a "structure of arrays" (all the x values, then all the y values) rather than an "array of structures" (x, y, z, x, y, z), when a kernel uses only some of the fields.

#### Scratchpads

A **scratchpad** is fast on-chip memory with no tags and no guessing. You decide what goes in, and it stays until you overwrite it. It's the right home for a tile of a matrix, a histogram being built by one group, or anything all threads in a group will read repeatedly. NVIDIA calls it shared memory, AMD calls it LDS, and Metal calls it threadgroup memory.

#### Big Last-Level Caches

As DRAM fell behind, designers spent more of the chip on large shared caches. AMD branded its version Infinity Cache. NVIDIA grew L2 from 6 MB on the RTX 3090 to 72 MB on the RTX 4090 and 96 MB on the RTX 5090, according to its own comparison table. A hit there saves a trip off the chip, which saves both time and a surprising amount of power.

#### Compression

GPUs also compress data in hardware. In **delta color compression**, a block of similar pixels is stored as one value plus small differences. It's lossless and invisible to your program. Usually it saves *bandwidth*, not capacity, because the memory is still reserved for the worst case. Apple describes a "universal image compression" feature in its M5 generation that extends this to more kinds of image access.

> **Try It Yourself (6 mins):** Particles are stored as an array of structures: position x, y, z and velocity x, y, z, plus mass and a 4-byte ID, 32 bytes each. A kernel only reads `x`. With 32-lane warps and 128-byte cache lines, how many lines does one warp's load touch? How many if all the `x` values are stored together?

### 11. DRAM: GDDR, HBM and LPDDR

Everything in the last section is a scheme to avoid this section. When data isn't on the chip, it comes from DRAM, and there are three families to know.

All of them follow the same equation: bandwidth is the number of wires times the speed of each wire. The families differ in which of those they push.

| | GDDR | HBM | LPDDR |
| :--- | :--- | :--- | :--- |
| Idea | Few wires, very fast | Thousands of wires, slower | Moderate speed, low power |
| Where it sits | Chips around the GPU on the board | Stacks inside the GPU's package | Next to the chip, often in the package |
| Good at | Bandwidth per dollar | Bandwidth per watt and per millimeter | Capacity and energy per bit |
| Bad at | Power, reach of the wires | Cost and packaging complexity | Peak bandwidth per pin |
| Seen in | Gaming cards | AI and supercomputing GPUs | Phones, laptops, some inference chips |

#### GDDR: Shouting Down a Few Wires

GDDR7 sends data with **PAM3** signaling: three voltage levels instead of two, so each symbol carries 1.5 bits. NVIDIA's RTX 5090 uses it at 28 gigabits per second per pin over 512 wires, for 1,792 GB/s. At such speeds, a few centimeters of circuit board becomes a radio-engineering problem, which is why you can't just keep adding pins.

#### HBM: Moving Next Door

**High Bandwidth Memory** takes DRAM dies, thins them, stacks them, and connects them vertically with **through-silicon vias** (TSVs), which are tiny metal columns through the chip. The stack sits a few millimeters from the GPU, joined by thousands of very fine wires in the package. Because the wires are short, each can run slower and use less energy per bit.

The HBM4 standard, published by JEDEC in April 2025, defines a 2,048-bit interface per stack at up to 8 gigabits per second per pin:

$$ 2048 \times 8 / 8 = 2{,}048 \ \text{GB/s per stack} $$

One stack beats the entire 512-bit GDDR7 bus above. Stacks may be up to 16 dies high, with up to 64 GB each. Memory makers and customers already run pins faster than the base standard: NVIDIA lists 22 TB/s for the 288 GB on a Rubin GPU, while AMD lists about 23.3 TB/s from 12 stacks on the Instinct MI455X.

#### LPDDR and Unified Memory

Phone-style memory looks out of place in a high-performance chip until you see the bus width. Apple's M5 Max reaches 614 GB/s from LPDDR by using a very wide interface, and shares it between CPU and GPU. Intel announced a data center inference GPU, code-named Crescent Island, with 160 GB of LPDDR5X: lots of capacity at lower cost, for work that's limited by memory size.

#### Rows, Banks and Why Order Matters

DRAM isn't truly "random access." Each bank opens one **row** at a time into a buffer. Reading more from the open row is fast. Switching rows costs tens of nanoseconds. A memory controller therefore reorders requests to group them by row, and spreads addresses across many channels so that no single one gets hammered. That adds latency and buys throughput: the GPU bargain again.

> **Try It Yourself (5 mins):** An accelerator has 8 HBM4 stacks and lists 22 TB/s. What data rate per pin does that imply? Is it above or below the 8 gigabits per second in the base standard?

### 12. The Roofline Model: Will It Be Fast?

This is the most useful picture in the guide. The **roofline model**, published by Samuel Williams, Andrew Waterman and David Patterson in 2009, answers one question: given a kernel and a machine, what's the best speed I could hope for?

You need one property of your kernel, its **operational intensity**: how many arithmetic operations it does per byte moved to or from memory.

$$ I = \frac{\text{operations}}{\text{bytes moved}} $$

Then performance is capped by whichever runs out first, math or memory:

$$ P = \min(\text{peak FLOPS},\ \text{bandwidth} \times I) $$

![A log-log plot. A line rises with slope 1,792 GB/s and flattens at 104.8 TFLOPS. Vector add and a five-point stencil are on the slope; an n-body-like kernel is under the flat part. The knee is at 58 flops per byte.](figures/fig04_roofline.svg)

*Figure 4. A roofline drawn from the RTX 5090's published peak and bandwidth. The three kernels are placed by calculation, not measurement.*

On a log-log plot it looks like the roof of a house. The sloped part is **memory-bound**: a faster chip won't help, only more bandwidth or less data. The flat part is **compute-bound**. The corner is the machine's **balance point**, or knee. For this card, that's 104.8 trillion divided by 1.792 trillion, or about 58 operations per byte.

#### Three Kernels, Worked

**Vector add,** `c[i] = a[i] + b[i]`. One operation. Two 4-byte reads and one 4-byte write, so 12 bytes. $I = 1/12 \approx 0.083$. The cap is $1792 \times 0.083 \approx 149$ GFLOPS, which is **0.14% of peak**. Nothing you do to the add itself can change that.

**A 5-point stencil**, where each output is a weighted mix of a grid cell and its four neighbors. In a simple form that's 5 operations. With a perfect cache, each input value is fetched once and used five times, so the traffic is 4 bytes in and 4 out. $I = 5/8 = 0.625$, and the cap is 1,120 GFLOPS, about 1.1% of peak. Without the cache, each output needs five reads, and it's three times worse.

**An n-body-style kernel**, where each loaded particle takes part in many interactions: say 100 operations per byte. That's past the knee, so the cap is the flat roof. Here clever math pays off.

#### How to Use It

1. Estimate $I$ with a pencil. Count operations and bytes for one thread.
2. Find which side of the knee you're on.
3. **On the slope?** Reduce bytes: smaller types, better reuse, fusing two passes into one so data is loaded once. **On the flat?** Improve the math: lower precision, matrix engines, less divergence.
4. Measure. If you're far below the roof, something else is wrong, such as divergence, poor coalescing or low occupancy.

> [!NOTE]
> **It's a ceiling, not a forecast.** The model ignores latency, caches of different speeds and instruction mix. You can draw extra, lower roofs for those: one for L2 bandwidth, one for "no FMA available." The first version is still where to start.

> **Try It Yourself (8 mins):** A kernel computes `y[i] = a*x[i] + y[i]` on 4-byte values. What's its operational intensity? What's its cap on a GPU with 600 GB/s of bandwidth and a 13 TFLOPS peak? If you switched to 16-bit values (and the peak doubled), how would the number of elements per second change?

### 13. Coherence, Ordering and Unified Memory

So far, threads have politely ignored each other. When they share data, you need rules about who sees what, and when. GPU rules are looser than CPU rules, on purpose.

#### Coherence, Mostly Not

CPU cores keep their caches **coherent**: if one core writes a value, others can't keep reading a stale copy. The hardware exchanges a lot of messages to guarantee it. With a hundred or more cores and thousands of threads, that traffic would be crushing, so GPU L1 caches are typically **not** kept coherent automatically. A write goes through to L2, and another core's L1 may hold the old value until it's told to drop it.

In practice, this means:

- Threads in one group can share data through the scratchpad, with a **barrier** in between.
- Threads in different groups shouldn't expect to see each other's ordinary writes during a dispatch, unless you use atomics or the coherent and volatile qualifiers your language offers.
- Between dispatches, the API or your explicit barriers make writes visible.

#### Memory Order

Even when a write is visible, it might not be visible in the *order* you wrote it. If thread A writes `data` and then sets `ready = 1`, thread B might see `ready` before `data`. **Memory fences** and acquire/release operations restore order where you ask for it. This is a famous source of bugs that show up on one vendor's GPU and not another's.

#### Atomics

An **atomic** operation, such as "add 1 to this counter and tell me the old value," happens as one unbreakable step. GPUs usually perform atomics at L2, because that's the one place all cores share. Thousands of threads hammering one counter will form a queue. The fix is to do the work locally first: count within each warp or group, then issue a single atomic for the total.

#### Virtual Memory

GPUs translate addresses too, through page tables and **TLBs** (translation lookaside buffers, which cache recent translations). A kernel that jumps randomly over many gigabytes can miss in the TLB on nearly every access. That appears as mysteriously long memory latency, and you'll see something like it in Section 30.

#### Unified Memory: Two Very Different Things

The phrase has two meanings:

- **Physically unified:** CPU and GPU share one pool of DRAM, as on Apple silicon, phones, game consoles and laptop chips. No copying is needed. The catch is that they also share its bandwidth.
- **Virtually unified:** CPU and GPU have separate memories but one address space, and pages migrate or get accessed over a link as needed. CUDA's managed memory works this way on a typical PC. It's very convenient, and it can be slow if pages bounce back and forth.

> **Try It Yourself (5 mins):** You need a 256-bin histogram of a billion bytes. Version A has every thread do one atomic add into a shared table. Version B has each group of 256 threads count 65,536 bytes in a private scratchpad table, then add its 256 totals to the shared one. How many atomic operations hit the shared table in each version?

## Part 3: The Specialists

### 14. The Graphics Pipeline in Hardware

A programmable core can do anything, but some jobs are so common and so regular that a dedicated circuit does them with a tiny fraction of the energy. Drawing triangles is the original example. Here is the path from a list of triangles to a picture, and which parts are fixed hardware.

```mermaid
flowchart TD
    subgraph R1[" "]
        direction LR
        A["Fetch vertices (fixed)"] --> B["Vertex or mesh shader (cores)"] --> C["Clip and cull (fixed)"] --> D["Rasterizer (fixed)"]
    end
    subgraph R2[" "]
        direction LR
        E["Early depth test (fixed)"] --> F["Fragment shader (cores)"] --> G["ROPs: depth, blend, write (fixed)"]
    end
    R1 --> R2
```

1. **Vertex work.** Each corner of each triangle is moved from its own model's coordinates to its place on screen. The math is 4×4 matrices, covered in *The "Pro Enough" Guide to 3D Math & Transformations*. It runs on the shader cores.
2. **Clipping and culling.** Triangles that are off screen, facing away, or too small to cover any pixel are thrown out. In a detailed scene, that's a large share of them.
3. **Rasterization.** The hardware works out which pixels each triangle covers.
4. **Depth test.** Pixels hidden behind something already drawn are dropped before any expensive work is done on them.
5. **Fragment shading.** A program runs for each surviving pixel to compute its color. This is usually where most of the time goes.
6. **ROPs.** The **render output units** do the final depth check, blend transparent colors, and write to the frame buffer.

#### The Geometry Bottleneck

The old pipeline fed vertices through a fixed front end, one after another. Scenes now contain far more triangles than pixels, and that front end became a bottleneck. Two add-ons tried to help:

- **Tessellation:** hardware that splits a coarse patch into many small triangles on the chip, so less geometry needs to be loaded from memory. It works, but the splitting patterns are fixed.
- **Mesh shaders:** a cleaner break. Geometry is pre-cut into **meshlets**, small clusters of perhaps 64 to 128 vertices. A compute-like shader processes each cluster and outputs triangles directly. An optional first stage (a *task*, *amplification* or *object* shader, depending on the API) can throw away an entire cluster before any of its vertices are touched.

Mesh shaders fit the lesson of Part 1. They turn a serial, order-dependent stage into independent groups of threads, which is what the cores are good at.

#### Order Without Waiting

There's a hidden promise in the pipeline: triangles must *appear* to be drawn in the order you submitted them. But fragments are shaded in parallel and finish in any order. The ROPs put things right by holding back results that overlap at the same pixel until it's their turn. It's a small miracle of plumbing, and compute shaders don't get it. If you write a rasterizer in compute, ordering is your problem.

> **Try It Yourself (4 mins):** A 3840×2160 image is drawn at 60 frames per second. How many pixels per second is that? The RTX 5090 has a published fill rate of 423.6 gigapixels per second. How many times over could it fill the screen each frame, and why would real games never get near that?

### 15. Rasterization: Edges, Quads and Hidden Pixels

How does a chip decide whether a pixel is inside a triangle? With a formula so simple that you can build it from a few adders.

#### Edge Functions

For an edge from point $A$ to point $B$, and a sample point $P$:

$$ E(P) = (B_x - A_x)(P_y - A_y) - (B_y - A_y)(P_x - A_x) $$

The sign says which side of the edge $P$ is on. If all three edges agree, the point is inside. The method was published by Juan Pineda in 1988, and hardware loves it for one reason. Moving one pixel to the right changes $E$ by a constant, $-(B_y - A_y)$. So after the first pixel, testing the next needs only one addition per edge, and a grid of pixels can be tested at once.

There's a bonus. The three edge values, divided by twice the triangle's area, are the **barycentric coordinates** of the point: the weights for blending the three corners' colors, depths and texture coordinates.

When a pixel center lands exactly on a shared edge, both triangles could claim it, or neither. A **fill rule** breaks the tie by direction, so every such pixel is drawn exactly once.

#### Coarse, Then Fine

Real rasterizers don't test every pixel on screen. They first test coarse blocks and discard the ones completely outside. The survivors are tested at pixel level.

**Hierarchical Z** uses the same idea for depth. The chip keeps the farthest depth in each block. If a new triangle's nearest point is behind that, the whole block is rejected with one comparison. This is why drawing roughly front to back helps.

#### Why Pixels Come in Fours

![A triangle over a pixel grid divided into two-by-two blocks. Twenty-six pixels are covered, and eighteen more, marked with an X, are helper pixels because they share a block with a covered one.](figures/fig05_raster_quads.svg)

*Figure 5. One small triangle covers 26 pixels but causes 44 to be shaded, because GPUs shade in 2×2 quads.*

GPUs shade in blocks of 2×2, called **quads**. The reason is texture filtering. To pick the right level of detail, the hardware needs to know how fast a texture coordinate is changing from one pixel to the next. It finds out by subtracting neighbors within the quad. If the triangle covers only part of the quad, the missing pixels are run anyway as **helper lanes**, and their results are thrown away.

For big triangles, the waste is only along the edges. For triangles about a pixel in size, up to three out of every four shaded pixels are helpers. That's a big part of why "just use more triangles" stops working, and why some engines (Unreal's Nanite is the famous example) rasterize tiny triangles with their own compute shaders instead.

> **Try It Yourself (8 mins):** A triangle has corners $A = (0,0)$, $B = (4,0)$ and $C = (0,4)$. Compute the three edge functions (A→B, B→C, C→A) at $P = (1,1)$ and at $Q = (3,3)$. Which point is inside? What are the barycentric weights of $P$?

### 16. Texture Units: The Unsung Workhorse

A **texture** is an image wrapped onto a surface. Reading one sounds like an ordinary memory load. It isn't, and it has had its own hardware since the very beginning.

#### One Sample, a Lot of Work

A single "sample this texture here" instruction can trigger all of this:

1. **Address math.** Convert coordinates between 0 and 1 into positions in the image, and handle wrapping at the edges.
2. **Level of detail.** Pick a **mipmap** level. Mipmaps are pre-shrunk copies of the image, each half the width and height of the last. Using one that matches the size on screen avoids shimmering, and it also keeps the cache happy.
3. **Fetch.** Read the four nearest texels (texture pixels).
4. **Decompress.** Textures are stored in fixed-rate compressed blocks (formats such as BC7 and ASTC) that can be decoded on the fly at any position.
5. **Filter.** Blend the four texels by distance. That's **bilinear** filtering. Doing it on two mipmap levels and blending the results is **trilinear**, with 8 texels. **Anisotropic** filtering takes several such samples along the direction in which the surface is stretched.
6. **Convert.** Turn the stored format into floating point, including undoing the sRGB color curve.

In shader code this would be dozens of instructions and several loads. The texture unit does it as a pipeline, and often finishes several bilinear samples per clock per core.

#### Morton Order: Storing Images for 2D

If an image is stored row by row, two pixels that touch vertically are thousands of bytes apart. A 2×2 fetch would hit two far-apart cache lines. So GPUs **swizzle** textures, storing them in small 2D blocks, often along a **Morton** (Z-shaped) curve, which interleaves the bits of x and y. Neighbors in 2D end up as neighbors in memory. Apple's machine learning talks recommend dispatching threadgroups in Morton or Hilbert order for the same reason.

#### Can Compute Code Use It?

Yes, and sometimes it should. If you need bilinear interpolation of 2D data and can accept the hardware's limited blending precision, the texture unit gives it to you nearly free. It also has its own path to cache, so it can relieve a busy load/store unit.

#### The Latency Is Real

A texture sample can take hundreds of cycles, even when it hits in the cache, because the pipeline is so long. Shaders depend on having enough warps to cover that. **Dependent** reads, where one texture's value decides where to read the next, add up those latencies one after another.

> **Try It Yourself (5 mins):** A mipmapped texture stores the full image, then quarter-size, sixteenth-size, and so on. How much extra memory do all the smaller levels add? Then: interleave the bits of $x = 5$ (101) and $y = 3$ (011), with $x$'s lowest bit first, to get the pixel's Morton index.

### 17. Immediate Mode vs. Tile-Based Rendering

There are two great schools of GPU design, and the difference comes down to one question: when do you pay for memory traffic?

![Two flow diagrams. In immediate mode, vertex work, rasterizing, shading and ROPs run in order, and DRAM color and depth are touched for every fragment. In tile-based rendering, triangles are sorted into tile lists in DRAM, then each tile is rasterized and shaded in on-chip tile memory, and only finished color goes to DRAM.](figures/fig06_immediate_vs_tiled.svg)

*Figure 6. The two schools. Orange arrows are off-chip traffic, which costs the most energy.*

#### Immediate Mode

An **immediate-mode renderer** (IMR) draws triangles as they come. For each fragment, it reads the old depth, compares, writes the new depth, and writes color. If a pixel is covered five times, it may do that five times. It's simple, it starts drawing right away, and it copes well with huge amounts of geometry. Desktop GPUs grew up this way, with big caches and compression to tame the traffic.

#### Tiles

A **tile-based renderer** splits a frame into two phases:

1. **Binning.** Process all the vertices first, and note which small screen tiles (often 32×32 pixels or so) each triangle touches.
2. **Per-tile rendering.** For each tile, load its triangle list and do all rasterizing, depth testing and blending in a small on-chip **tile memory**. Then write the finished color out once.

Depth values usually never leave the chip at all. Here's a rough estimate from `code/models.py`, for a 2560×1440 screen at 60 frames per second with each pixel covered three times, 4 bytes each for color and depth, and no caches or compression:

| Approach | Frame-buffer traffic |
| :--- | ---: |
| Immediate mode | 7.96 GB/s |
| Tile-based | 0.88 GB/s |

On a phone with a small battery and shared memory, that's decisive. Arm, Imagination, Qualcomm and Apple GPUs all come from this tradition.

#### Deferred: Shade Only What You See

**Tile-based deferred rendering** (TBDR), pioneered by Imagination's PowerVR and used by Apple, goes one step further. Before shading anything in a tile, it determines which surface is visible at every pixel. Hidden surfaces are never shaded, whatever order you drew them in. Apple calls the step hidden surface removal.

#### No Free Lunch

- The triangle lists live in memory, so scenes with enormous triangle counts make binning expensive.
- Anything that needs the finished picture halfway through a frame forces the tiles to be written out and reloaded.
- Transparent objects can't be skipped, so they defeat the "shade once" benefit.

And the line is blurring. Desktop chips have used tile-like binning tricks for years, and Qualcomm's Adreno has offered both tiled and direct modes under the name FlexRender.

#### What It Means for Your Code

On tilers, tell the API what you need. Metal and Vulkan ask for a **load action** and a **store action** on each render target. If you say "clear" and "don't care," the chip skips reading the old contents and skips writing the depth buffer. If you carelessly say "load" and "store" for everything, you've turned the main advantage off.

> **Try It Yourself (6 mins):** How many 32×32 tiles cover a 2560×1440 screen? How much tile memory does one tile need for 4 bytes of color and 4 bytes of depth per pixel? How about with 4× multisampling, where every pixel stores four of each?

### 18. Ray Tracing Units and BVHs

Rasterization asks, "Which pixels does this triangle cover?" **Ray tracing** asks the reverse: "What does the ray through this pixel hit?" That question handles shadows, reflections and bounced light naturally. It's also a nightmare for a GPU, because rays that start together scatter in all directions.

#### Don't Test Everything: The BVH

With a million triangles, you can't test each ray against all of them. The answer is a tree of boxes called a **bounding volume hierarchy**, or BVH. The root box holds the whole scene. Each node's children hold parts of it. If a ray misses a box, it misses everything inside.

![Left: a scene with four boxes of three triangles each, and a ray passing through boxes B and E but missing C and D. Right: the matching tree, with C and D skipped.](figures/fig07_bvh.svg)

*Figure 7. A tiny BVH. Solid blue boxes are hit and opened; dashed orange boxes are skipped with everything in them.*

In a good tree, the work grows with the *logarithm* of the triangle count. Real trees are wide, because loading one node with several boxes makes better use of a memory access. AMD, for instance, moved from 4-wide to 8-wide nodes in RDNA 4.

#### The Box Test

A box is three pairs of parallel planes, or **slabs**. For each axis, find where the ray enters and leaves the slab. The ray hits the box if the *latest entry* comes before the *earliest exit*:

```python
def ray_box(origin, inv_dir, lo, hi):
    t0, t1 = 0.0, math.inf
    for o, d, l, h in zip(origin, inv_dir, lo, hi):
        a, b = (l - o) * d, (h - o) * d
        t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
    return t0 <= t1
```

It's a handful of subtractions, multiplies and comparisons, always the same. That's perfect for fixed hardware.

#### What the Unit Does

```mermaid
flowchart TD
    A["Shader launches a ray"] --> B["RT unit: fetch BVH node"]
    B --> C{"Box tests: any hits?"}
    C -- "inner node" --> B
    C -- "leaf" --> D["Triangle tests"]
    D --> E{"Need shader code? (e.g. leaf cutouts)"}
    E -- "yes" --> F["Run any-hit code on the cores"]
    F --> B
    E -- "no" --> G["Record closest hit"]
    G --> H["Return hit to shader"]
```

(Simplified: after a leaf, traversal goes on until no closer box remains.) The traversal loop is horribly divergent, since every ray takes a different path through the tree. Running it on ordinary lanes would waste most of them. A dedicated unit gives each ray its own little state machine, so one ray's long trip doesn't hold up its neighbors. Meanwhile, the shader core gets on with other warps.

#### Divergence Comes Back

After traversal, 32 neighboring rays may have hit 32 different materials, each needing a different shader. One response is to **reorder**: regroup threads so that those needing the same code run together. NVIDIA calls it Shader Execution Reordering. Apple describes a hardware reorder stage for intersection functions. Direct3D's Shader Model 6.9 made shader execution reordering part of the standard API in 2026.

#### Building the Tree

Moving objects mean updating the BVH every frame. A quick **refit** just grows and shrinks the boxes, and quality slowly decays. A **rebuild** costs more and makes a better tree. APIs therefore use two levels: a bottom-level tree for each object, and a small top-level tree of object placements that's cheap to rebuild.

> **Try It Yourself (7 mins):** A ray starts at $(0,0)$ and travels in direction $(1, 0.5)$. A 2D box spans $x$ from 2 to 4 and $y$ from 2 to 3. Find the entry and exit times for each axis, then decide whether the ray hits. Then try the same ray with a box spanning $y$ from 1.5 to 3.

### 19. Matrix Engines and Systolic Arrays

A large neural network spends nearly all its arithmetic on one operation: multiplying matrices. If one operation dominates, build a circuit for it.

#### Why Not Just Use the Lanes?

Multiplying two $N \times N$ matrices takes $N^3$ multiply-adds on only $2N^2$ inputs. Each number is used $N$ times. On ordinary lanes, each of those uses reads the value from the big register file again, and a separate instruction is issued for every step. A matrix engine reads each value *once* and reuses it inside the unit. You get far more arithmetic per register read and per instruction, and those reads are where the energy was going.

#### The Systolic Array

The classic design is a grid of simple multiply-add cells. Values of one matrix flow in from the left, values of the other from the top. Each cell multiplies the pair that meets there, adds it to a running total, and passes both values on to its neighbors. The name comes from the heart: data is pumped through in rhythm. H. T. Kung and Charles Leiserson described the idea in the late 1970s.

![A four by four grid of cells partway through a multiplication. Values of A enter from the left, each row delayed by one more cycle, and values of B enter from the top. Ten of the sixteen cells are busy.](figures/fig09_systolic.svg)

*Figure 8. A 4×4 systolic array in its fourth cycle. Each busy cell shows the pair it is multiplying. The staggered start makes the right values meet.*

The version in `code/models.py` multiplies two 4×4 matrices in 10 cycles, and the result matches the ordinary method. In general, a single $N \times N$ product takes $3N - 2$ cycles, because of the time to fill and drain. That overhead shrinks when you stream many matrices through back to back, which is why matrix hardware loves big batches and long sequences.

#### Two Philosophies

- **GPUs** put a modest matrix unit in every shader core: NVIDIA's Tensor Cores, Intel's XMX engines, AMD's matrix units, Apple's Neural Accelerators. The unit shares registers and caches with the ordinary lanes, so code can switch freely between matrix math and everything else.
- **TPUs**, Google's chips, start from a few large matrix units with software-managed memory beside them, a vector unit for the rest, and a compiler that plans data movement in advance. Google's first version, in service since 2015, had one 256×256 array of 8-bit cells. There are no thousands of threads hiding latency, because the schedule is known ahead of time.

Neither is simply better. The GPU adapts to whatever researchers invent next. The TPU spends less on flexibility. The two have been drifting toward each other for years.

#### How You Reach Them

Mostly through libraries: cuBLAS and cuDNN, AMD's equivalents, Metal Performance Shaders, or a framework such as PyTorch. Shading languages now expose them too, under names such as cooperative matrices in Vulkan, the linear algebra features in Shader Model 6.10, and tensor operations in Metal 4.

> **Try It Yourself (6 mins):** A 16×16 systolic array multiplies one pair of 16×16 matrices. How many cycles does it take? What fraction of the cell-cycles does useful work? What if 100 pairs are streamed through with no gaps, so each extra pair adds 16 cycles?

### 20. Number Formats: From FP32 to FP4

One of the biggest sources of AI speedups over the past decade is slightly embarrassing: use worse numbers. Half the bits means half the memory, half the traffic, and multipliers that shrink even faster than that, because a multiplier's area grows roughly with the *square* of the digits it handles.

#### Sign, Exponent, Fraction

A floating-point number is scientific notation in binary. The **exponent** bits set the range, from tiny to huge. The **fraction** bits set the precision, or how finely you can distinguish neighbors.

![Bit layouts for six formats, showing sign, exponent and fraction bits: FP32 has 8 and 23, FP16 has 5 and 10, BF16 has 8 and 7, FP8 E5M2 has 5 and 2, FP8 E4M3 has 4 and 3, FP4 E2M1 has 2 and 1.](figures/fig08_number_formats.svg)

*Figure 9. Where the bits go. Every format is a bargain between range and precision.*

These values come from `code/models.py`:

| Format | Largest value | Smallest normal value | Spacing just above 1 |
| :--- | ---: | ---: | ---: |
| FP32 | $3.4 \times 10^{38}$ | $1.2 \times 10^{-38}$ | 0.00000012 |
| FP16 | 65,504 | 0.000061 | 0.00098 |
| BF16 | $3.4 \times 10^{38}$ | $1.2 \times 10^{-38}$ | 0.0078 |
| FP8 E5M2 | 57,344 | 0.000061 | 0.25 |
| FP8 E4M3 | 448 | 0.016 | 0.125 |

- **FP16** has decent precision but overflows past 65,504, which bites during training.
- **BF16** is FP32 with the last 16 bits chopped off. It has the same range and is easy to convert.
- **FP8** comes in two flavors in the Open Compute Project's specification: E4M3 for precision and E5M2 for range.
- **FP4 E2M1** has exactly eight magnitudes: 0, 0.5, 1, 1.5, 2, 3, 4 and 6. That's the entire list.

#### How Can Four Bits Possibly Work?

By sharing a scale. In **block** formats, such as the MX (microscaling) family, 32 small numbers share one 8-bit scale factor. Each number only has to describe its position *relative* to its block. MXFP4 therefore costs $4 + 8/32 = 4.25$ bits per value. NVIDIA's NVFP4 is a similar idea with its own block layout.

And neural networks are tolerant. A sum of thousands of slightly wrong products has errors that partly cancel. The accumulation is done at higher precision, so the total doesn't suffer from the small format's coarse steps. *The "Pro Enough" Guide to Building LLMs* covers quantization from the model's side.

#### Where You Can't Cheat

Physics simulations, geometry with large coordinates and financial totals often need FP32 or FP64. Consumer GPUs run FP64 very slowly. NVIDIA's white paper states that GB202 does it at 1/64 the FP32 rate, included so that such programs run correctly rather than quickly.

> [!IMPORTANT]
> **Always ask which format a FLOPS number uses.** A chip quoted at 50 petaFLOPS in FP4 might do 4 petaFLOPS in FP16 and a fraction of one in FP32. All three can be true at once. Those happen to be close to NVIDIA's own published figures for one Rubin GPU.

> **Try It Yourself (6 mins):** Round these to the nearest FP4 E2M1 magnitude: 0.7, 2.4, 5.2, 9. Now divide the four numbers by a shared scale of 1.5 first, round, and multiply back. Did the error on the largest number improve? How many gigabytes do the weights of a 70-billion-parameter model take in FP16 and in MXFP4?

### 21. Neural Rendering and Upscaling

If matrix engines are sitting there and shading pixels is expensive, there's an obvious temptation: compute fewer pixels and let a neural network fill in the rest.

#### Temporal Upscaling

Render at, say, half the width and half the height. Shift the camera by a fraction of a pixel each frame, so that successive frames sample slightly different points. Then combine them, using **motion vectors** from the game engine to find where each surface point was in the previous frame. Over several frames, you gather enough samples to rebuild a high-resolution image.

The hard part is deciding when the old information is wrong. When something moves out of the way, the newly revealed area has no history. Handwritten rules tend to ghost or flicker. A trained network makes better guesses. NVIDIA's DLSS, AMD's FSR (its recent, learned versions), Intel's XeSS and Apple's MetalFX all belong to this family.

#### Denoising and Frame Generation

- **Denoising:** ray tracing a clean image needs hundreds of rays per pixel. Real-time renderers fire a few and use a network to turn the grainy result into a smooth one.
- **Frame generation:** a network creates whole frames between, or beyond, the rendered ones. Motion looks smoother, but your input isn't read any more often, so it doesn't make a game *respond* faster. Interpolating between two frames even adds delay, since the second one has to exist first.

#### The Newest Step

In 2026, NVIDIA introduced DLSS 5, which it calls 3D-guided neural rendering. The engine's frame and motion data guide a network that produces the final lighting and materials. Arm announced the Mali G2-Ultra NX, its first GPU with neural accelerators built into the shader cores, aimed at bringing upscaling to phones. Whether generated detail counts as "real" graphics is an argument you can have with your friends. As hardware design, the direction is clear: part of each frame's time now belongs to the matrix engines.

#### Why Designers Care

This changes the balance of the chip. If only a quarter of the pixels are shaded, you may prefer more matrix units to more ROPs. It also puts neural networks *inside* the graphics pipeline, with a hard deadline of a couple of milliseconds. That's why graphics APIs have been adding matrix operations to ordinary shaders.

> **Try It Yourself (5 mins):** A game renders at 1280×720, upscales to 2560×1440, and then generates one extra frame for every rendered one. What fraction of the displayed pixels were actually shaded? If the game renders 60 real frames per second, how many frames are shown, and how often does it read your input?

## Part 4: Build PebbleGPU, Then Meet a Real One

### 22. The Machine and Its Instruction Set

Time to make all of this concrete. **PebbleGPU** is one shader core, simulated cycle by cycle in about 280 lines of Python (`code/toygpu/toygpu.py`). It runs real programs and computes correct answers, while counting what they cost. Every number in Sections 22 to 28 is real output from it.

The default machine:

| Part | Setting |
| :--- | :--- |
| Lanes per warp | 8 |
| Warp slots | 8 |
| Issue | 1 instruction per cycle |
| Add, multiply, FMA latency | 4 cycles |
| Divide, square root | 16 cycles, one warp accepted every 4 cycles |
| Cache | 8 KB, 4-way, 32-byte lines, 20-cycle hits |
| DRAM | 200-cycle latency, one 32-byte line every 2 cycles |

Do the spec-sheet arithmetic from Section 6. Peak math is 8 lanes × 2 = **16 operations per cycle**. Peak bandwidth is 32/2 = **16 bytes per cycle**. The knee of the roofline is at 1 operation per byte. That's a far more generous balance than a real GPU's, and it keeps the experiments easy to read.

#### The Instructions

| Kind | Instructions |
| :--- | :--- |
| Arithmetic | `MOV ADD SUB MUL MAD MIN MAX FLOOR MOD` |
| Slow arithmetic | `DIV SQRT` |
| Comparison (writes a predicate `p0`–`p3`) | `SLT SGE SEQ` |
| Memory | `LD rd, raddr, #base` and `ST rs, raddr, #base` |
| Control | `IF p`, `ELSE`, `ENDIF`, `LOOP`, `BREAK p`, `ENDLOOP`, `EXIT` |

`tid` is the thread's ID, and `#` marks a constant. `MAD` is the multiply-add. Here's vector add, for 1,024 elements:

```text
LD   r1, tid, #0        ; a[i]
LD   r2, tid, #1024     ; b[i]
ADD  r3, r1, r2
ST   r3, tid, #2048     ; c[i]
EXIT
```

Run it from Python:

```python
import numpy as np
from toygpu import Config, Core
import kernels as K

n = 16
mem = np.ones(3 * n)                     # a, b, then c
stats = Core(Config(warp_slots=2)).run(K.vecadd(n), n, mem)
print(mem[2*n:])                         # sixteen 2s
for step in stats.trace:                 # (cycle, warp, instruction, active lanes)
    print(step)
```

The trace starts with loads on cycles 0, 1, 2 and 3, alternating between warps 0 and 1. Then nothing at all happens until cycle 204, when the first `ADD` issues. In 212 cycles, the core issued 10 instructions. That long silence is what the rest of this part fights.

#### What's Left Out

Instruction fetch, register-bank conflicts, multiple cores, virtual memory, atomics, barriers and DRAM rows are all missing. Any of these can dominate on real hardware. A model is useful when it's wrong in ways you know about.

> **Try It Yourself (8 mins):** Run the snippet above from the `code/toygpu` folder. Why does the first `ADD` issue at cycle 204 and not 202? (Hint: DRAM accepts one line every 2 cycles, and four loads went out.)

### 23. The Mask Stack, in Code

Divergence sounded complicated in Section 4. Here's the whole mechanism, straight from the simulator. `m` is the current mask, `w.stack` holds saved ones, and `target` is where to jump if a side is empty:

```python
elif op == "IF":                            # remember the mask, then narrow it
    p = w.p[int(args[0][1:])]
    w.stack.append((m.copy(), m & ~p))
    w.mask = m & p
    if not w.mask.any():
        w.pc = target                       # nobody took this side: skip it
elif op == "ELSE":
    outer, other = w.stack[-1]
    w.mask = other.copy()
    if not w.mask.any():
        w.pc = target
elif op == "ENDIF":
    w.mask = w.stack.pop()[0]
```

`IF` saves two masks: the one to restore at the end, and the lanes that still owe a visit to the `else` side. That's the entire trick. Nested branches work because each pushes its own entry.

Arithmetic then respects the mask with one line: `w.r[rd][m] = out[m]`. All the lanes compute, but only active ones write. That's what real hardware does as well, apart from saving power in lanes that are off.

#### Loops

```python
elif op == "LOOP":
    w.stack.append((m.copy(), None))
elif op == "BREAK":                         # lanes with p set leave the loop
    w.mask = m & ~w.p[int(args[0][1:])]
elif op == "ENDLOOP":
    if w.mask.any():
        w.pc = target + 1                   # someone is still looping
    else:
        w.mask = w.stack.pop()[0]
```

Lanes that break are simply switched off. The warp keeps going around until the mask is empty, and then everyone comes back at once. There's the slowest-lane rule from Section 4 in three lines.

> [!NOTE]
> **A limit of this simple design:** `BREAK` must not appear inside an `IF` within the loop, because the `ENDIF` would restore the mask and switch the departed lanes back on. Real instruction sets handle it with extra mask registers. Finding out *why* it breaks is a good way to check that you understand the stack.

#### Testing It

Masking bugs give answers that are right for most threads, which makes them nasty. The test file therefore compares every kernel against plain Python or NumPy, including awkward cases: 100 threads (so the last warp is half empty), loops with zero trips, and branches where runs of threads are 1, 3, 8 and 64 long. It also checks timings that can be worked out by hand, such as four warps hiding a 4-cycle ALU perfectly.

> **Try It Yourself (8 mins):** A warp of 8 lanes has the mask 11111111 (lane 0 on the left). The outer `IF` is true for lanes 0–5. Inside it, an inner `IF` is true for lanes 4–7. Write down the mask inside the inner `IF`, inside the inner `ELSE`, after the inner `ENDIF`, and inside the outer `ELSE`.

### 24. The Clock, the Scoreboard and the Scheduler

The heart of the simulator is a loop: find out which warps are ready, pick one, issue it, and advance the clock by one.

#### Who's Ready?

The scoreboard is just a dictionary that maps a register name to the cycle when its value will be available:

```python
def ready_cycle(self, w, prog):
    op, args, _ = prog[w.pc]
    t = max((w.ready_at.get(a, 0) for a in args), default=0)
    if op in SFU:
        t = max(t, self.sfu_free)
    if op in ("LD", "ST"):
        t = max(t, self.lsu_free)
    return t
```

An instruction waits for its registers (a **data hazard**) and for its unit (a **structural hazard**). Notice that the destination is checked along with the sources, so a slow load can't overwrite the result of a later, faster instruction.

#### Who Goes?

```python
def pick(self, ready):
    if self.cfg.scheduler == "gto":
        for w in ready:
            if w.id == self.last:               # greedy: stay on the same warp
                return w
        return min(ready, key=lambda w: w.id)   # then the oldest
    after = [w for w in ready if w.id > self.last]
    return min(after or ready, key=lambda w: w.id)
```

Both policies from Section 8 fit in a few lines. In hardware, the round-robin version is a classic circuit called an arbiter. You'll see one, and *prove* that it works, in Section 38.

#### Skipping the Boring Parts

If no warp is ready, the simulator jumps straight to the earliest cycle at which one will be. The skipped cycles still count. This makes it far quicker to run without changing any result, and serious simulators use the same idea.

#### Replacing Finished Warps

A kernel can have more warps than there are slots. When one exits, a waiting one takes its place immediately. Real GPUs do this at the level of whole groups, since a group's scratchpad has to be allocated and freed as a unit.

> **Try It Yourself (8 mins):** Ten dependent `ADD`s run on one warp with a 4-cycle latency. About how many cycles is that? With four warps doing the same? Check with: `Core(Config(warp_slots=4)).run("MOV r1, #0\n" + "ADD r1, r1, #1\n"*10 + "EXIT", 32, np.zeros(1)).cycles`

### 25. The Memory System

The load/store unit does the coalescing described in Section 10. In NumPy it's one line:

```python
lines = np.unique(addr[w.mask].astype(int) // LINE_WORDS)
```

Take the active lanes' addresses, convert them to line numbers, and drop the duplicates. Each distinct line then costs one cycle in the LSU, one cache lookup, and, if it misses, a 2-cycle turn on the DRAM bus.

#### The Stride Experiment

Each of 1,024 threads loads one word, and neighboring threads read words that are `stride` apart. Sixteen warps are resident.

| Stride (words) | Lines fetched | Cycles |
| ---: | ---: | ---: |
| 1 | 128 | 384 |
| 2 | 256 | 528 |
| 4 | 512 | 1,040 |
| 8 | 1,024 | 2,064 |
| 16 | 1,024 | 2,064 |

The program is identical, and so is the number of loads. At stride 1, the run is limited by issuing instructions: three per warp for 128 warps, or 384. From stride 4 on, it's limited by the DRAM bus: 512 lines × 2 cycles, plus some start-up. The time stops growing at 8 because a line holds 8 words. Once every lane has its own line, it can't get worse.

Remember this shape. It comes back in Section 30 on a real GPU, and tells you that chip's effective line size.

#### Misses in Flight

When a line is fetched, the cache records the cycle at which it will arrive. A second request for the same line before then doesn't go to DRAM again. It just waits for the first one. Hardware keeps this information in **miss status holding registers** (MSHRs). For GPUs they matter enormously, because many warps ask for the same data at nearly the same time.

#### Stores

Stores write through to DRAM and don't wait for a reply. They still use the bus. A "free" store can slow down everyone else's loads.

> **Try It Yourself (8 mins):** Predict the number of DRAM lines for a stride of 3 with 1,024 threads. Then check with `Core(Config(warp_slots=16)).run(K.strided(3), 1024, np.ones(8192)).dram_lines`.

### 26. Experiment 1: Vector Add and Occupancy

Now the first real experiment. Run the 1,024-element vector add and change only the number of warps allowed on the core at once.

| Resident warps | Cycles | Cycles that issued something |
| ---: | ---: | ---: |
| 1 | 26,624 | 2.4% |
| 2 | 13,506 | 4.7% |
| 4 | 6,780 | 9.4% |
| 8 | 3,446 | 18.6% |
| 16 | 1,852 | 34.6% |
| 32 | 1,200 | 53.3% |
| 64 | 978 | 65.4% |

![Left: a falling curve of cycles against resident warps, following perfect scaling until about 16 warps and then flattening toward a dashed line at 768 cycles marked DRAM limit. Right: bars showing lane use of 65 percent for runs of 1, 2 and 4 same-way threads and 94 percent for 8 and 16.](figures/fig12_toy_results.svg)

*Figure 10. Left: more warps hide more latency, until the memory bus becomes the limit. Right: the divergence experiment from Section 28.*

Each doubling nearly halves the time at first. The core isn't computing faster. It's waiting for many things at once. Then the curve bends, and the roofline says why. The kernel moves 384 lines at 2 cycles each, so it can never finish in fewer than **768 cycles**. At 64 warps it takes 978. More warps would barely help, and more *lanes* wouldn't help at all.

#### Registers Are Occupancy

Suppose the core has room for 256 registers per lane position in total. A kernel compiled to use 16 registers per thread fits 16 warps: 1,852 cycles. If a careless change makes it use 64, only 4 warps fit, and it takes 6,780. The instructions executed are *the same*, and it runs 3.7 times slower. This is the "one innocent local array" from Section 9.

#### Too Many Warps

More isn't always better. In the next test, each of 16 warps walks four times through its own private 1 KB of data. The cache holds 8 KB, enough for eight warps' worth.

| Warp slots | Cache hit rate | DRAM lines | Cycles |
| ---: | ---: | ---: | ---: |
| 16 | 0% | 2,048 | 27,876 |
| 8 | 75% | 512 | 25,047 |
| 4 | 75% | 512 | 43,130 |

With 16 warps, each one's data is pushed out before it comes around again, and *every* access misses. That's **cache thrashing**. With 8, only the first pass misses, using a quarter of the memory traffic and finishing sooner, even though fewer warps run at a time. With 4, the cache works just as well, but there's no longer enough parallel work to hide the latency. The best point is in the middle.

What about the scheduler? Switching from round-robin to greedy-then-oldest at 16 warps gives 27,504 cycles, hardly any better. With latencies this long, a greedy warp stalls at once and everyone gets a turn anyway. *How many* warps compete mattered more than their order. That's one pattern on one toy machine, not a law, but it's a useful corrective to the idea that a clever scheduler fixes everything.

> **Try It Yourself (10 mins):** Predict what happens to the 16-warp thrashing case if you double the cache to 128 sets. Then test it: `Core(Config(warp_slots=16, cache_sets=128)).run(K.private_walk(32, 4), 128, np.ones(4096)).line()`. Did both the hit rate and the cycles do what you expected?

### 27. Experiment 2: Matrix Multiply

One thread computes one element of $C = A \times B$, by walking along a row of $A$ and down a column of $B$:

```text
LOOP
  LD   r7, r3, #0          ; A[i][k]
  LD   r8, r4, #1024       ; B[k][j]
  MAD  r5, r7, r8, r5      ; sum = A*B + sum
  ADD  r3, r3, #1          ; next column of A
  ADD  r4, r4, #32         ; next row of B
  ADD  r6, r6, #1
  SGE  p0, r6, #32
  BREAK p0
ENDLOOP
```

Every CPU programmer knows the trap: walking *down* a column of $B$ jumps a full row each time and wrecks the cache. The classic fix is to store $B$ by columns. Does that help here?

| $B$ stored | Scheduler | Cycles | Hit rate |
| :--- | :--- | ---: | ---: |
| By rows | Round-robin | 50,064 | 96.9% |
| By rows | Greedy-oldest | 48,148 | 96.9% |
| By columns | Round-robin | 46,605 | 99.3% |
| By columns | Greedy-oldest | 46,297 | 99.3% |

Only about 7%. The famous CPU fix is nearly irrelevant, and coalescing is why. The eight threads in a warp compute eight *neighboring* columns of $C$. At each step, they read eight neighboring words of one row of $B$, which is exactly one cache line. The "bad" layout for one thread is the *good* layout for a warp.

The remaining difference has a subtler cause. In the row layout, all warps need a brand-new line of $B$ at every step, so everyone stalls together each time. In the column layout, a line lasts eight steps.

#### Where Did the Cycles Go?

Look at the instruction mix instead. The loop has 9 instructions with its `ENDLOOP`, and just *one* does useful arithmetic. The kernel performs 65,536 floating-point operations of real multiply-add work in about 46,600 cycles, or 1.4 per cycle on a machine that can do 16. Loop counting and address math ate the rest. (The simulator's own `flops` counter is higher, since it counts the address `ADD`s too.)

Real compilers unroll the loop to spread that overhead. Real GPUs go further, with load instructions that include an address offset, and with matrix engines where one instruction does an entire tile of multiply-adds. Section 19's hardware exists because of this table.

> **Try It Yourself (10 mins):** If the loop were unrolled four times, so the two `ADD` address updates, the counter, the compare, the break and the jump happened once per four `MAD`s, how many instructions would each group of four steps need? (Assume loads can use different `#base` offsets for the extra steps.) What's the best-case speedup in issued instructions?

### 28. Experiment 3: Branches, Loops and a Triangle

#### An `if` With Two Expensive Sides

Every thread does 8 multiply-adds, going one way or the other. The threads alternate direction in *runs*: with a run of 1, odd and even threads differ. With a run of 8, whole warps agree.

| Run length | Cycles | Lanes doing work |
| ---: | ---: | ---: |
| 1, 2 or 4 | 3,342 | 65.4% |
| 8, 16 or 1,024 | 2,318 | 94.4% |

There's a cliff exactly at the warp size. Below it, everything pays for both sides. It doesn't matter whether threads alternate singly or in fours. At 8 and above, divergence vanishes. If you measured a real GPU this way, you could *discover* its warp width without reading any documentation. Section 30 does.

(Why 94% and not 100%? An empty side still issues one instruction in which no lane is active: the `ELSE` for warps that skipped the first side, or the `ENDIF` for the others. Bookkeeping isn't free.)

#### Uneven Loops

Next, 1,024 threads loop a random number of times, mostly short with a few long. Then the *same* counts are sorted, so that neighbors are similar.

| Order | Cycles | Lanes doing work |
| :--- | ---: | ---: |
| Shuffled | 18,464 | 41.2% |
| Sorted | 8,811 | 93.6% |

The same total work took less than half the time, just from choosing who sits next to whom. Sorting, binning or compacting work before processing it is one of the most powerful tricks in GPU programming, and it's what shader execution reordering does for rays.

#### Draw Something

Finally, a triangle, with one thread per pixel on a 32×16 screen. Each thread evaluates the three edge functions from Section 15. If it's inside, it computes a depth, tests it against the buffer, and does some "shading" (six square roots). This is the depth buffer it produced, with digits showing the first decimal of the depth:

```text
................................
...222..........................
....223333444...................
....223333444455556.............
.....233334444555666677778......
.....33334444555566667777888....
......33344445555666677778......
......333444455566667777........
.......344445555666677..........
.......3444455556666............
........44445556666.............
........444555566...............
.........445555.................
.........4455...................
..........5.....................
................................
```

A GPU, however small, drew that. Now for the interesting part. Each warp covers 8 pixels, but in what shape?

| Warp's footprint | Cycles | Lanes doing work | DRAM lines |
| :--- | ---: | ---: | ---: |
| 8×1 (a row) | 3,152 | 90.3% | 102 |
| 4×2 (a block) | 3,001 | 93.2% | 138 |
| 1×8 (a column) | 3,448 | 87.1% | 370 |

The compact block wins on divergence, because fewer warps straddle the triangle's edge. But the frame buffer is stored row by row, so the block touches more cache lines than the row does. The column is worst at both. This is precisely why real GPUs use compact pixel blocks *and* store images in small 2D tiles, so that the shape of the warp and the shape of the memory agree.

> **Try It Yourself (10 mins):** In `code/toygpu`, change `shade_steps` to 1 and then to 24 in a call to `K.raster(32, 16, tile, shade_steps=...)` for tiles (8,1) and (4,2). Give it memory with `np.concatenate([np.ones(512), np.zeros(512)])`. For which setting does the block's advantage grow, and why?

### 29. The Real Thing: Compute on a Mac GPU With Metal

A simulator proves you understand your own model. Now for real silicon. `code/metal/gpubench.swift` is about 320 lines of Swift with shaders written in the **Metal Shading Language**, a C++ dialect.

#### The Shape of Any GPU Program

The steps are the same in every API, under different names:

```mermaid
sequenceDiagram
    participant C as CPU program
    participant Q as Command queue
    participant G as GPU
    C->>C: compile shader, make buffers
    C->>C: record commands in a buffer
    C->>Q: commit
    Q->>G: launch threads
    G-->>C: completed, with GPU timestamps
    C->>C: read results
```

In Swift, the core of it looks like this:

```swift
let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
let library = try! device.makeLibrary(source: shaders, options: options)

let cb = queue.makeCommandBuffer()!
let enc = cb.makeComputeCommandEncoder()!
enc.setComputePipelineState(pipeline)
enc.setBuffer(data, offset: 0, index: 0)
enc.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
enc.endEncoding()
cb.commit()
cb.waitUntilCompleted()
let seconds = cb.gpuEndTime - cb.gpuStartTime
```

`makeLibrary(source:)` compiles the shader text while the program runs.

And here's the divergence kernel, in full:

```cpp
kernel void divergence(device float *out [[buffer(0)]], constant float2 &c [[buffer(1)]],
                       constant uint &iters [[buffer(2)]], constant uint &run [[buffer(3)]],
                       uint id [[thread_position_in_grid]]) {
    float x = float(id & 1023) / 1024.0f;
    if (((id / run) & 1) == 0) {
        for (uint i = 0; i < iters; i++) x = fma(x, c.x, c.y);
    } else {
        for (uint i = 0; i < iters; i++) x = fma(-x, x, c.x);
    }
    out[id] = x;
}
```

#### Measuring Without Fooling Yourself

Benchmarks lie easily. These rules are built into the program:

- **Use the GPU's own timestamps,** not a stopwatch on the CPU, or you'll measure the driver.
- **Warm up.** The first run includes setup, and the GPU may still be at a low clock.
- **Make the results matter.** Compilers delete work whose result is unused. An early version of the 16-bit test reported 12,000 teraFLOPS, because its "keep this alive" check compared against a number that 16 bits can't represent. The compiler worked that out and removed the entire loop.
- **Repeat, interleave and use the median.** Each case ran 15 times after a warm-up lap (9 times for latency), going around all the cases each time, so one busy moment can't spoil a single case.
- **Report the machine's state.** GPU timing is sensitive to other work. While other jobs were using this Mac, some results were up to three times slower. The figures in Section 30 come from the last of eight full runs. The final four, made when the machine was quiet, had medians within about 1% of each other for the divergence and peak-rate tests, and within about 5% on every point of the roofline.

> **Try It Yourself (15 mins):** Build and run `gpubench` on your own Mac, twice: once with nothing else going on, once while playing a video. Which experiment changes most? If you don't have a Mac, port the `divergence` kernel to CUDA, HIP or WebGPU.

### 30. What the Hardware Said

These results are from an Apple M5 Max with 40 GPU cores and 64 GB of memory, on macOS 27.3. They describe one chip and one program. Expect different numbers and similar *shapes* elsewhere.

![Four charts. A: divergence time is twice as long for runs of 1 to 16 threads and drops to one at 32 and above. B: useful bandwidth falls in halves from 567 to 36 GB/s as neighbors spread from 4 to 64 bytes apart, then levels off. C: latency per load climbs in steps from 30 to 883 nanoseconds as the working set grows. D: a measured roofline rising and then flattening near 11,000 GFLOPS.](figures/fig13_m5max_results.svg)

*Figure 11. Measured on an Apple M5 Max. A: divergence. B: stride. C: latency of dependent loads. D: roofline.*

#### A. Divergence: There's the Cliff

| Threads in a row going the same way | Time | Compared with no divergence |
| :--- | ---: | ---: |
| 1, 2, 4, 8 or 16 | 22.68 ms | 1.98× |
| 32 | 11.38 ms | 0.99× |
| 64 | 11.40 ms | 0.99× |
| All the same | 11.47 ms | 1.00× |

It's the simulator's result, on real silicon. Two equal paths cost double, right up to a run of 16. At 32 the penalty disappears completely. That matches the SIMD-group width of 32 that Metal reports for this kernel.

**Uneven loops** behave too. With exponentially distributed trip counts, the program predicts from the counts alone that shuffled order uses 24.7% of the lanes, so sorting should be 4.05× faster. Measured: **3.74×** (2.82 ms against 0.75 ms). The lockstep model explains nearly all of it.

#### B. Stride: Finding the Line Size

The same 16.8 million four-byte loads, with neighbors spread farther apart:

| Bytes between neighbors | Time | Useful data rate |
| ---: | ---: | ---: |
| 4 | 0.12 ms | 567 GB/s |
| 8 | 0.22 ms | 301 GB/s |
| 16 | 0.47 ms | 144 GB/s |
| 32 | 0.93 ms | 72 GB/s |
| 64 | 1.84 ms | 36 GB/s |
| 128 | 1.92 ms | 35 GB/s |

Each doubling halves the useful rate, until 64 bytes, where it levels off. That suggests memory is being fetched in 64-byte pieces for this pattern. Apple doesn't publish the figure, so treat it as an inference from one experiment. At the bad end, about 15 of every 16 bytes moved are thrown away.

#### C. Latency: A Staircase

One thread follows a chain in which each load gives the address of the next, so nothing can overlap.

| Working set | Time per load |
| ---: | ---: |
| 8 KB – 128 KB | 30–38 ns |
| 512 KB | 118 ns |
| 2 MB | 161 ns |
| 8 MB – 32 MB | 388–413 ns |
| 128 MB | 515 ns |
| 512 MB | 883 ns |

You can see the levels of the hierarchy as steps. Even the *fastest* step is around 30 nanoseconds. A CPU's L1 answers in roughly 1 nanosecond. This is the latency that all those warps are there to hide.

There's a puzzle here too. In runs made while the machine was busy, the 512 MB case was *faster*, at about 420 to 450 ns. A likely explanation is power management: with a single thread running, an otherwise quiet chip may leave its memory system at a low clock. Missing in the TLB may also add to the top step. This experiment can't separate the two. When a measurement surprises you, say so. Don't polish it away.

#### D. A Measured Roofline

The memory-bound side sits at about **599 GB/s**, or 98% of the 614 GB/s Apple publishes. The dedicated peak test reached **13.07 TFLOPS** in FP32 and **25.26 TFLOPS** in FP16. (The roofline kernel, with its simpler loop, levels off a bit lower, at about 11.9.) So the knee is near 13,070 / 599, or 22 operations per byte.

#### The Matrix Engine Shows Itself

Last, a 4096×4096 matrix multiply using Apple's own MPSGraph library:

| Precision | Library matrix multiply | Best from ordinary lanes |
| :--- | ---: | ---: |
| FP32 | 15.05 TFLOPS | 13.07 TFLOPS |
| FP16 | 64.43 TFLOPS | 25.26 TFLOPS |

In FP16, the library runs at **2.6 times** the rate we could get from the ordinary lanes with pure multiply-adds. That can't come from better loops. Some other hardware must be doing the work, which fits Apple's description of a Neural Accelerator in every M5 GPU core. (We didn't check with the profiler's utilization counter, which would confirm it.)

> **Try It Yourself (8 mins):** Use the measured figures. How long should this GPU take to run `c[i] = a[i] + b[i]` on 100 million FP32 elements? And a kernel that loads 100 million values and does 200 operations on each? Say which limit applies in each case.

## Part 5: The Whole Chip and Beyond

### 31. Command Processors, Queues and Drivers

Your CPU never tells a shader core what to do. It writes a to-do list and rings a bell. Understanding that hand-off explains stutters, mysterious idle time, and why "make fewer, bigger dispatches" is such common advice.

#### The Path of a Dispatch

```mermaid
flowchart TD
    subgraph R1[" "]
        direction LR
        A["App records commands"] --> B["Driver writes command buffer"] --> C["Doorbell: new work"] --> D["Command processor reads it"]
    end
    subgraph R2[" "]
        direction LR
        E["Dispatcher splits work into groups"] --> F["Shader cores"] --> G["Fence signals: done"]
    end
    R1 --> R2
```

1. Your program calls the API. The **driver** turns those calls into a **command buffer**, written in the GPU's own packet format, in memory that both sides can see.
2. The driver writes to a **doorbell**, a special address that tells the GPU new work exists.
3. The **command processor**, a small processor on the GPU, reads the packets: set this state, bind that shader, launch a million threads.
4. A **dispatcher** cuts the launch into groups and hands them to cores with room. A group needs warp slots, registers and scratchpad, all at once.
5. When everything is finished, a **fence** value is written to memory, so the CPU or another queue can see it.

The CPU and GPU run at the same time, often a frame or more apart. If the CPU stops to wait for a result after every dispatch, both of them spend most of their time idle.

#### Several Queues

GPUs expose separate queues for graphics, compute and copying. **Async compute** means running a compute job at the same time as graphics, to soak up cores that would otherwise wait. While a shadow map is keeping the rasterizer busy, for example, the cores have little to do. It helps when the two jobs need *different* resources. It hurts when both fight over the same bandwidth.

#### Barriers

The GPU will happily start your second dispatch before the first is finished. If the second reads what the first wrote, you need a **barrier**. A barrier can do three jobs: wait for earlier work, flush or invalidate caches, and change an image's compression layout. Too few, and you get flickering corruption. Too many, and the chip drains to empty again and again.

#### Who Decides What Runs?

The operating system shares the GPU among programs. Traditionally, the driver on the CPU did much of this scheduling. Recent chips move it onto the GPU. NVIDIA's Blackwell white paper describes a RISC-V processor at the front of the chip, the AI Management Processor, that schedules work from multiple contexts such as a game and an AI model.

Interrupting a running GPU, called **preemption**, is costly, because hundreds of kilobytes of registers per core may need to be saved. It's also why a runaway shader can freeze your screen until a watchdog resets the GPU.

#### GPU-Driven Work

The latest trend is to remove the CPU from the loop. With **indirect** commands, one compute shader writes the arguments of the next draw. **Work graphs** in Direct3D 12 let shaders launch other shaders directly.

> **Try It Yourself (5 mins):** Submitting a dispatch and waiting for it costs 100 microseconds of overhead (an example figure). You have 1,000 jobs of 20 microseconds each. How long does it take to submit and wait one at a time? How long if all 1,000 go in one command buffer?

### 32. Programming Models and Shader Compilers

There are many ways to talk to a GPU, and people argue about them the way others argue about text editors. Underneath, they all describe the same machine.

| Model | Runs on | In a sentence |
| :--- | :--- | :--- |
| CUDA | NVIDIA | The oldest and largest compute ecosystem; C++ with extensions |
| HIP / ROCm | AMD (HIP code can also target NVIDIA) | Deliberately close to CUDA, so porting is mostly renaming |
| SYCL | Several vendors, notably Intel | Standard C++ from the Khronos Group, one source file for host and device |
| OpenCL | Many | The older portable C-style standard; still found in embedded and mobile |
| Metal | Apple | One API for graphics, compute and ML on Apple devices |
| Vulkan | Windows, Linux, Android, others | Explicit, portable and wordy; graphics plus compute |
| Direct3D 12 | Windows, Xbox | Microsoft's explicit API, with shaders in HLSL |
| WebGPU | Browsers | A safe, portable subset with its own shading language, WGSL |

As of December 2026, WebGPU ships in Chrome, Edge, Firefox and Safari, though availability still depends on operating system and version. Matrix hardware is reachable from most of these too, sometimes through extensions.

#### Which One?

For AI research, most people start with CUDA or a framework that sits on top of it. For a Mac or iPhone app, use Metal. For cross-platform graphics, use Vulkan or an engine that hides it. For learning with zero installation, WebGPU is a delight. And don't agonize. Warps, occupancy and bandwidth carry over directly. Only the spelling changes.

#### Compiled Twice

GPU instruction sets change with every generation, and vendors don't promise compatibility. So most programs ship an **intermediate representation** (IR): PTX for CUDA, SPIR-V for Vulkan, DXIL for Direct3D, AIR for Metal. The driver on your machine then translates the IR into the real instructions.

That second compile is why games "compile shaders" on first launch, and why an uncompiled shader can cause a hitch in the middle of play. It's also why the same program can speed up or slow down with a driver update.

#### What the Compiler Worries About

*The "Pro Enough" Guide to Compiler Design* covers compilers in general. A shader compiler has some unusual concerns:

- **Register pressure is occupancy.** A CPU compiler has a fixed set of registers to fill. A GPU compiler can use *more*, at the price of fewer warps. It has to guess which trade is better.
- **Uniform or varying?** If a value is the same for every lane (a constant, say), it can be computed once in a **scalar** register rather than 32 times. AMD's instruction set has separate scalar registers and instructions for this.
- **If-conversion.** Short branches become selects. Long ones stay branches.
- **Restructuring control flow.** The mask stack needs neatly nested code, so a tangle of `goto`s must be untangled first.
- **Static scheduling.** Where the hardware doesn't track fixed-latency hazards, the compiler must insert the waits.

> [!TIP]
> **Look at the machine code once.** The free website Compiler Explorer (godbolt.org) shows CUDA compiler output in the browser, and AMD's Radeon GPU Analyzer shows the instructions and register use for shaders. Ten minutes of reading what your loop became is worth an hour of guessing.

> **Try It Yourself (10 mins):** Which values in this kernel body are *uniform* (the same for all lanes) and which are *varying*? `float s = scale * 2.0; float x = input[id]; for (int i = 0; i < 8; i++) x = x * s + table[i]; output[id] = x;` How many times must a smart compiler load `table[3]` per warp?

### 33. Links: From PCIe to a Rack-Sized GPU

One GPU is never enough for the biggest jobs, and every GPU has to get its data from somewhere. As data travels farther, bandwidth falls off a cliff at each boundary.

| Path | Published bandwidth |
| :--- | :--- |
| GPU to its own HBM4 (NVIDIA Rubin) | Up to 22 TB/s |
| GPU to other GPUs over NVLink 6 (per Rubin GPU) | 3.6 TB/s, both directions added |
| CPU to GPU over NVLink-C2C (Vera Rubin) | 1.8 TB/s |
| PCIe 7.0, 16 lanes (standard, June 2025) | Up to 512 GB/s, both directions added |
| PCIe 5.0, 16 lanes (as on an RTX 5090) | About 128 GB/s, both directions added |

#### The Host Link

On a typical PC, the CPU and GPU talk over PCIe. At about 64 GB/s in each direction, filling 32 GB of GPU memory takes half a second at best. Reading it once from the GPU's own GDDR7 takes about 18 milliseconds. So upload once, keep data on the GPU, and never bounce intermediate results through the CPU if you can avoid it.

#### GPU to GPU

**NVLink** is NVIDIA's private high-speed link, and NVLink switches connect many GPUs so that each can read and write the others' memory. Its Vera Rubin NVL72 rack joins 72 GPUs with 260 TB/s of total NVLink bandwidth. AMD's Helios rack also has 72 GPUs with a similar published total, using **UALink** carried over Ethernet. UALink is an open standard from an industry group; its 1.0 specification, from April 2025, allows up to 1,024 accelerators.

Engineers split the problem in two. **Scale-up** is the tightly coupled group that behaves almost like one giant GPU. **Scale-out** connects many of those groups with a conventional network such as InfiniBand or Ethernet.

#### What They Say to Each Other

Training a neural network needs the same few patterns over and over, called **collectives**. In an **all-reduce**, every GPU contributes a list of numbers and all receive the sum. In the standard **ring** method, each GPU passes pieces to its neighbor, and every GPU sends about

$$ 2 \times \frac{N-1}{N} \times D $$

bytes for $N$ GPUs and $D$ bytes of data. The surprise is that this barely depends on $N$. Adding GPUs doesn't add to the traffic on each link.

#### Splitting a Model

- **Data parallel:** every GPU has the whole model and different data. All-reduce the gradients.
- **Tensor parallel:** each layer's matrices are cut up across GPUs. This communicates constantly, so keep it inside a scale-up group.
- **Pipeline parallel:** different layers live on different GPUs, as in a factory line.
- **Expert parallel:** mixture-of-experts models route each token to a few sub-networks, scattered over many GPUs.

*The "Pro Enough" Guide to Building LLMs* shows where these matter in practice. For games, multi-GPU has mostly died out. Modern renderers reuse so much of the previous frame that alternating frames between cards stopped making sense.

> **Try It Yourself (6 mins):** Eight GPUs all-reduce 10 GB of gradients with a ring. How much does each GPU send? How long does that take at 50 GB/s in each direction? At 1,800 GB/s? If the math for one step takes 200 milliseconds, in which case does communication dominate?

### 34. Power, Clocks and Dark Silicon

Ask a chip architect what limits performance today, and the answer usually isn't transistors. It's heat.

#### Where Power Goes

The power used by switching logic is roughly

$$ P \approx \alpha\, C\, V^2 f $$

where $C$ is the capacitance being charged, $V$ the voltage, $f$ the clock frequency, and $\alpha$ the fraction of circuits switching in each cycle. Higher clocks also *need* higher voltage. So near the top of the range, power grows roughly with the *cube* of frequency. Drop voltage and clock by 10% each and power falls to about $0.9^3 = 73\%$.

That's the deep reason GPUs are wide. Twice the lanes at half the clock can do the same work for a fraction of the power.

#### The End of the Free Ride

For decades, each smaller transistor also ran at a lower voltage, so a full chip of them used the same power. This was **Dennard scaling**, and it broke down in the mid-2000s. Transistor counts kept climbing, but voltage stopped falling. Now a big chip can hold more transistors than it can afford to switch at once. The part that must stay idle is called **dark silicon**.

Dark silicon changes the economics of specialized hardware. If you can't power everything at once anyway, a ray-tracing unit or a video encoder that sits idle most of the day isn't such a waste. While it runs, it does its job for far less energy than general lanes would.

#### Moving Data Costs More Than Math

At a 2014 chip conference, Mark Horowitz of Stanford presented energy estimates that architects still quote. On the older process he analyzed, fetching and controlling one instruction in a CPU cost about 70 picojoules, compared with a few for the arithmetic itself. A DRAM access took one to two *nanojoules*, hundreds of times more than the operation it feeds. The absolute numbers have shrunk since, but the lesson has held. **Arithmetic is cheap. Instructions and distance are expensive.**

Now reread the guide so far with that in mind. SIMT spreads one instruction's cost across 32 lanes. Matrix engines reuse each register read. Tiles, big caches and HBM all shorten trips. Low precision moves fewer bits. It's all the same battle.

#### Turbo, Throttling and Gating

- **DVFS** (dynamic voltage and frequency scaling) adjusts clocks many times a second to stay within power and temperature limits. That's why two identical cards can benchmark differently.
- **Clock gating** stops the clock to idle blocks. **Power gating** cuts their supply entirely, and takes longer to wake.
- **Power limits are design choices.** NVIDIA lists 575 watts for the RTX 5090. Intel lists 230 watts for the Arc Pro B70. AMD hasn't published a power figure for the MI455X that we could find.

> **Try It Yourself (6 mins):** Design A has 1,000 lanes at 2.0 GHz and 1.0 volt. Design B has 2,000 lanes at 1.0 GHz and 0.7 volts. Which does more operations per second? Using $P \propto \text{lanes} \times V^2 f$, what's B's power compared with A's? What does B cost you instead?

### 35. Wafers, Yield and the Price of Big Chips

GPUs are among the largest chips anyone makes, and size has a price that grows faster than area.

#### The Hard Limit

Chips are printed by projecting a pattern onto a silicon wafer, one field at a time. In today's EUV machines, the field is 26 × 33 millimeters, or 858 mm². No single die can be larger. NVIDIA gives the size of its GB202 as 750 mm², not far from the wall.

High-NA EUV, the next generation of machine, prints finer details but with a field *half* as big, about 429 mm². So future big chips will be under even more pressure to be built from pieces.

#### Dies per Wafer

A wafer is a 300 mm circle, and rectangles don't fit neatly into circles. A standard estimate, for die area $A$ and wafer diameter $d$, is

$$ N \approx \frac{\pi (d/2)^2}{A} - \frac{\pi d}{\sqrt{2A}} $$

The second term is what's lost around the edge.

#### Yield

Some dies have defects. If defects land at random with an average density $D_0$, the chance that a die of area $A$ has none is given by the simple **Poisson model**:

$$ Y = e^{-A D_0} $$

![A chart of defect-free dies against die area for three defect densities. At a density of 0.10, a 200 square millimeter die yields 82 percent and an 800 square millimeter die yields 45 percent.](figures/fig10_yield.svg)

*Figure 12. Yield falls exponentially with area. The defect densities are example values. TSMC, for one, doesn't publish absolute figures for its processes.*

#### Worked Example

Take $D_0 = 0.10$ defects per cm² and an 800 mm² (8 cm²) die.

- Dies per wafer: $70685.8/800 - 942.5/40 = 88.4 - 23.6 \approx 64$.
- Yield: $e^{-8 \times 0.10} = e^{-0.8} = 44.9\%$.
- Good dies: about 29.

Now four 200 mm² dies in place of each big one:

- Dies per wafer: 306. Yield: $e^{-0.2} = 81.9\%$. Good dies: 251.
- Divide by four: material for about **62 full products, against 29**.

That's more than double from the same wafer, before counting what it costs to join them up again.

#### Harvesting: Selling the Broken Ones

GPUs have a wonderful advantage here. They're made of many identical cores, so if one is broken, you can switch it off. The full GB202 has 192 SMs, and the RTX 5090 ships with 170. The same chip can also be sold in cheaper models with even more turned off.

In `models.py`, suppose the 800 mm² die has 96 cores covering 60% of its area, and that any four may be bad. The share of sellable dies jumps from 44.9% to **72.6%**. Allowing more than four adds almost nothing, because the remaining losses come from defects in the parts that have no spares. Good designers add redundancy to those as well: spare rows in memory, for example.

(The Poisson model is a simplification. Real defects cluster, which makes real yields somewhat better than it predicts for large dies.)

> **Try It Yourself (8 mins):** With $D_0 = 0.10$ per cm², compute the yield and the approximate number of good dies per wafer for a 600 mm² chip. Then do it for two 300 mm² halves. How many complete products does each approach give?

### 36. Chiplets, Packaging and Process Nodes

If big dies are expensive and the printing field is limited, the answer is to build a "chip" out of several. Those pieces are **chiplets**, and joining them has become as important as making the transistors.

![A cross-section. Two HBM stacks sit at the sides on logic base dies. Between them, compute dies are stacked on cache and I/O dies. Everything sits on an interposer or silicon bridges, which sits on a package substrate.](figures/fig11_package.svg)

*Figure 13. A generic modern accelerator package, seen from the side. It isn't any one product, and it isn't to scale.*

#### Ways to Join Dies

- **On the substrate:** put dies side by side on an ordinary package board. It's cheap, with relatively few, relatively power-hungry wires.
- **2.5D, on an interposer:** place dies on a slab of silicon carrying very fine wiring. TSMC's CoWoS family is the best-known example, and it's how HBM reaches the GPU. Variants use small silicon **bridges** only where they're needed, not a full slab.
- **3D stacking:** put one die directly on top of another. **Hybrid bonding** joins copper pads directly, with no solder bumps, so the connections are extremely dense. The catch is getting power in and heat out.

#### Why Graphics Is Harder to Split

AI and scientific workloads split nicely, since software already expects many GPUs. Graphics expects *one* GPU: one frame, one triangle order, one set of caches. Traffic between dies would have to be enormous. AMD's RX 7900 series offered a compromise, keeping the shader cores on one die and moving caches and memory controllers onto separate small dies.

#### Mix and Match Nodes

Chiplets needn't share a process. Logic keeps shrinking, but SRAM (cache) has nearly stopped, and analog circuits for I/O barely shrink at all. So put the compute on the newest, costliest process and everything else on an older one. AMD's Instinct MI455X is a good example. As described at its launch, its compute dies are made on TSMC's N2 process, stacked on larger base dies that hold cache and fabric, made on N3P.

#### What a "Nanometer" Means Now

Nothing on a "2 nm" chip is 2 nanometers long. **Node names** are brand names for a generation. Compare density, power and speed figures instead, and be careful when comparing across companies.

Real changes are happening under the names. **Gate-all-around** transistors, used in TSMC's N2 (in volume production since late 2025), wrap the gate entirely around the channel to leak less. **Backside power delivery** moves the power wiring to the underside of the wafer, leaving the top free for signals. TSMC plans it for its A16 process under the name Super Power Rail.

> [!NOTE]
> **Transistor counts need context.** NVIDIA lists 336 billion transistors for Rubin, but that's a whole package with two compute dies. Chip counts, package counts and even whole-rack counts get quoted in the same breath.

> **Try It Yourself (6 mins):** A package needs 8 good compute dies, 2 good base dies and 8 good HBM stacks. If each part has a 99% chance of still being good after assembly, what fraction of packages work? What does that tell you about testing every die *before* assembly?

### 37. How the Vendors Compare

This section describes *approaches*, using published documents as of December 2026. It doesn't pick a winner. Figures come from each vendor unless noted, and "peak" always means peak.

#### Five Philosophies

| Vendor | Characteristic choices | What isn't published |
| :--- | :--- | :--- |
| NVIDIA | 32-wide warps; matrix and RT units in every SM; proprietary scale-up links; one architecture family from gaming to data center | Detailed schedulers; die sizes for some data center parts |
| AMD | Separate families for gaming (RDNA) and data center (CDNA); published instruction set manuals; large shared caches; aggressive chiplets | Power for MI455X |
| Intel | Smaller 16-wide vector engines grouped into Xe-cores; matrix (XMX) engines throughout; open-source Linux drivers | Full details of unreleased parts |
| Apple | TBDR; unified memory; dynamic on-chip memory allocation; one API | Clock speeds, lane counts, cache and register file sizes |
| Arm, Qualcomm, Imagination | Tile-based designs with power first; Arm and Imagination license theirs to chipmakers | Many microarchitecture details |

#### NVIDIA

**Blackwell** covers both gaming and data center chips. In the consumer GB202, a full chip has 192 SMs, 92.2 billion transistors, a 128 MB L2 and a 512-bit memory bus. It added 4-bit support to the Tensor Cores and new RT hardware for clusters of triangles and for hair.

**Rubin** is the 2026 data center generation. NVIDIA's page, which marks its specifications as preliminary, lists 224 SMs, 288 GB of HBM4 at up to 22 TB/s, and 50 petaFLOPS of NVFP4 inference per GPU. We didn't find an official figure for its register file or L2 size.

#### AMD

**RDNA 4** (Radeon RX 9000 series) pairs 32-wide SIMDs into compute units, and two of those into a Workgroup Processor. The RX 9070 XT has 64 compute units and a 64 MB Infinity Cache.

**CDNA 5** (Instinct MI455X) is AMD's 2026 data center design. AMD lists 432 GB of HBM4 at 23.3 TB/s and up to 40 petaFLOPS in FP4. Detailed launch coverage by ServeTheHome describes eight compute dies on two base dies with 192 MB of L2, and a shift toward 32-wide waves. (Older CDNA parts used 64.)

#### Intel

**Xe2** splits each Xe-core into eight vector engines, each with eight hardware threads. A thread can use 128 registers, or 256 if it gives up half the threads. That's the occupancy trade of Section 9 as an explicit setting. The Arc Pro B70, released in early 2026, has 32 Xe-cores and 32 GB of GDDR6. **Crescent Island**, a data center part based on Xe3P, was announced in 2025 with customer sampling planned for the second half of 2026.

#### Apple

The **M5** generation added a Neural Accelerator to each GPU core. The M5 Max, announced in March 2026, joins two dies in one package, with up to 40 GPU cores and 614 GB/s of unified memory bandwidth. Apple explains the *behavior* of its GPUs well in developer videos, but rarely gives sizes. Independent researchers have reverse-engineered a lot, and their findings should be read as careful measurements, not specifications.

#### Arm, Qualcomm and Imagination

Phone GPUs live within a few watts, so nearly all are tilers. **Qualcomm** described its Adreno X2 as having 21 MB of on-chip high-performance memory, in four slices, usable for tiles, caches or compute data. **Arm's** Mali G2-Ultra NX, announced in September 2026, puts neural accelerators in the shader cores. **Imagination**, the pioneer of TBDR, added neural cores to its E-Series.

#### The Contrast: TPUs

Google's TPUs aren't GPUs. There's no rasterizer and no swarm of threads: just large matrix units, vector units, software-managed memory and a compiler in charge. In 2026, Google split its eighth generation in two. **TPU 8t**, for training, has 216 GB of HBM and scales to 9,600 chips. **TPU 8i**, for inference, has 288 GB plus 384 MB of on-chip SRAM. That such different starting points now share so many ingredients (HBM, low precision, lots of SRAM, huge interconnects) tells you those ingredients are what the workload demands.

> **Try It Yourself (8 mins):** Compute bytes of memory bandwidth per FP4 operation, at peak, for Rubin (22 TB/s, 50 petaFLOPS) and MI455X (23.3 TB/s, 40 petaFLOPS). Express each as operations per byte. How does that compare with the RTX 5090's FP32 figure from Section 6, and why might it still be useful for AI?

### 38. From RTL to Tape-Out

How does an idea like "a round-robin scheduler" turn into metal and silicon? In outline, it goes like this. (Bugs found in verification send you back to the RTL, over and over.)

```mermaid
flowchart TD
    subgraph R1[" "]
        direction LR
        A["Architecture model"] --> B["RTL"] --> C["Verification"] --> D["Synthesis to gates"]
    end
    subgraph R2[" "]
        direction LR
        E["Place and route"] --> F["Signoff checks"] --> G["Tape-out"] --> H["Silicon bring-up"]
    end
    R1 --> R2
```

#### The Model

First, architects write a simulator, like PebbleGPU but with far more detail. They run hundreds of workloads on it and argue over cache sizes. It's much cheaper to be wrong in C++ than in silicon.

#### RTL

Then designers describe the hardware at the **register-transfer level** (RTL), usually in SystemVerilog. It looks like programming, but it isn't. Every line exists at once, as a circuit. Here's a complete round-robin scheduler for four warps, from `code/rtl/lane_alu.sv`:

```systemverilog
assign after      = ~(last | (last - 4'd1));
assign candidates = |(ready & after) ? (ready & after) : ready;
assign grant      = candidates & (~candidates + 4'd1);   // lowest set bit
always_ff @(posedge clk)
    if (rst)         last <= 4'b1000;
    else if (|grant) last <= grant;
```

It does the same thing as the Python `pick` function in Section 24. `after` marks the warps numbered higher than the last winner. If any of those is ready, choose among them. Otherwise wrap around. The last trick isolates the lowest set bit.

#### Verification: Most of the Work

A software bug is a patch. A hardware bug can be a new set of masks, months of delay and a great deal of money. So teams generally have more people checking the design than writing it. In the long-running industry survey conducted by Siemens and Wilson Research, only 5% of chip projects in 2026 reported fully working silicon on the first try, down from about 14% in 2024.

The main tools are **constrained random simulation** (throw millions of legal but strange inputs at it), **coverage** (did we test every case we care about?), **emulation** (load the design into racks of programmable hardware and boot real software), and **formal verification** (prove a property mathematically).

You can do that last one on your laptop. `properties.sv` states three rules for the arbiter:

```systemverilog
assert ((grant & (grant - 4'd1)) == 0);     // never two warps at once
assert ((grant & ~ready) == 0);             // never a warp that isn't ready
assert ((grant != 0) == (ready != 0));      // never idle while someone waits
```

Run it from the `code/rtl` folder:

```bash
uvx --from yowasp-yosys yowasp-yosys -q check.ys
```

The open-source tool Yosys proves that no input, in any reachable state, can break the rules. When we planted a bug in a copy of the arbiter, the proof failed, as it should. Always check that your checker can say no.

#### Gates, Then Geometry

**Synthesis** converts RTL into logic gates. The same script turns a tiny ALU (4 lanes, 16 bits, four operations, with an execution mask) into 1,535 simple cells, including 64 flip-flops. Now picture 21,760 lanes of 32-bit floating-point FMA.

**Place and route** decides where each cell sits and how the wires run. At this stage, distance becomes real. A signal can't cross a big GPU in one clock cycle, which is why the layout is so regular and why every long path is broken up with registers.

**Signoff** checks timing at different temperatures and voltages, power, and whether the layout obeys the foundry's rules. Then the final files go to the foundry. That's **tape-out**, named after the days when the data was shipped on magnetic tape. Months later, the first chips come back and **bring-up** begins, with everyone holding their breath.

> **Try It Yourself (8 mins):** By hand, run the arbiter with `last = 0010` (warp 1 went last) and `ready = 1011` (warps 0, 1 and 3 are ready; bit 0 is on the right). What are `after`, `candidates` and `grant`? Which warp goes next, and which after that if `ready` doesn't change?

### 39. Open Designs You Can Read

Commercial GPU designs are secret. Happily, several research and hobby designs are not, and reading one is the best next step after this guide.

| Project | What it is | Good for |
| :--- | :--- | :--- |
| **tiny-gpu** | A minimal GPU in fewer than 15 SystemVerilog files | Your first read; written to teach |
| **Vortex** | A full RISC-V GPU from university research, with software stack | Seeing a real design with caches, compilers and FPGA support |
| **MIAOW** | An open implementation based on AMD's Southern Islands instruction set | Comparing with a published commercial ISA |
| **Nyuzi** | An experimental GPU-like processor with a wide vector unit | An alternative take, with thorough documentation |
| **Accel-Sim** | A detailed simulator for NVIDIA-like GPUs | Architecture research and "what if" studies |

#### A Reading Route

1. **tiny-gpu.** Find the scheduler, the register file and the load/store unit. You already know what each does. Notice what's missing: at the time of writing, its README lists branch divergence among possible future additions. Check the repository's license situation before reusing code. We found no license file.
2. **Vortex.** Skip the top level at first. Look for its thread-mask instructions, its wavefront scheduler and its cache. The project includes a cycle-level simulator, so you can run code without buying an FPGA. Its version 3 release in 2026 widened support for graphics and tensor work.
3. **A paper.** Pick one idea from this guide, such as warp scheduling, and read the paper that introduced it. You now have the vocabulary.

#### Put Your Own on a Chip

You really can. An **FPGA** board, a chip full of reconfigurable logic, runs your design today. **Tiny Tapeout** is a shared program in which many small designs go on one real chip, so each person pays for only a little area. LibreLane, an open-source flow that grew out of OpenLane, takes RTL all the way to a layout using open process kits such as SKY130. A full GPU won't fit in a Tiny Tapeout tile, but a masked ALU like ours is a plausible size for a first try. Check current prices and tile sizes on its site.

> **Try It Yourself (20 mins):** Open the tiny-gpu repository on GitHub and find the file that decides which thread or instruction runs next. Write three sentences on how it differs from PebbleGPU's scheduler. Is it hiding latency?

### 40. Something Broke, Now What? The Playbook

Your GPU code is slow, or wrong. Work from the top, and change one thing at a time.

```mermaid
flowchart TD
    A["Is the answer right?"] -- "no" --> B["Races, bounds, precision"]
    A -- "yes" --> C["Is the GPU busy?"]
    C -- "no" --> D["Fix submission and transfers"]
    C -- "yes" --> E["Near the roofline?"]
    E -- "yes" --> F["Cut bytes or change algorithm"]
    E -- "no" --> G["Check divergence, coalescing, occupancy"]
```

#### Step 0: Get a Trustworthy Number

Use GPU timestamps. Warm up first. Take the median of many runs. Make sure the result is used, or the compiler may delete the work. If a number looks too good, it is.

#### It's Wrong

| Symptom | Likely cause | What to try |
| :--- | :--- | :--- |
| Different answer each run | Race: two threads touch the same location | Atomics, a barrier, or one writer per location |
| Right on one vendor, wrong on another | A missing barrier, or an assumed warp width | Turn on API validation; query the width, never hard-code it |
| Last few elements wrong | Partial final group or warp | Test sizes such as 1, 31, 33 and 1,000 |
| NaN or infinity | FP16 overflow past 65,504, or dividing by zero | Rerun in FP32; if it's cured, scale your values |
| Tiny differences from the CPU | FMA rounding, or a different order of summing | Expected; compare with a tolerance |
| Screen freezes, then recovers | Watchdog reset after a very long dispatch | Split the work; look for an endless loop |
| Garbage or crash | Out-of-bounds access | Enable shader validation or bounds checks |

#### It's Slow and the GPU Is Idle

- **Lots of small dispatches?** Batch them.
- **Waiting after each one?** Queue several, and wait only at the end.
- **Copying back and forth?** Keep data on the GPU.
- **Stutters the first time?** Shaders are being compiled. Build pipelines ahead of time.

#### It's Slow and the GPU Is Busy

Estimate the operational intensity and find your roof (Section 12). Then match the profile:

| What the profiler hints | What it probably means | What to try |
| :--- | :--- | :--- |
| Bandwidth near the published peak | Memory-bound; you've hit the slope | Smaller types, tiling, fusing passes |
| Many bytes moved, few used | Poor coalescing or stride | Structure of arrays; swap loop order across lanes |
| Few active lanes per instruction | Divergence | Sort or bin work; compact finished threads; shorten the tail |
| Low occupancy **and** idle lanes | Too many registers or too few threads | Smaller live ranges, FP16, split the kernel, more threads |
| High occupancy, poor hit rate | Cache thrashing | Fewer threads per core, smaller tiles |
| Queues at atomics | Contention | Combine within a warp or group first |
| Busy lanes, far below matrix peak | Matrix work on ordinary lanes | Use the vendor's library |

Profilers to know: Xcode's Metal debugger and Instruments for Apple, Nsight for NVIDIA, Radeon GPU Profiler for AMD, Graphics Performance Analyzers for Intel, and RenderDoc for inspecting frames across vendors.

#### The Ten-Minute Experiments

When you don't have a profiler, or don't believe it, experiments work:

1. **Halve the resolution or element count.** If the time doesn't drop, you're limited by overhead or the CPU.
2. **Remove the math, keep the loads.** Same time? Memory-bound.
3. **Keep the math, read one constant address.** Much faster? Memory-bound, again.
4. **Force every thread down the same path.** Much faster? Divergence.
5. **Sort the input.** Much faster? Divergence or locality.

> **Try It Yourself (8 mins):** Diagnose each case. (a) A kernel takes 4 ms. With its arithmetic removed, it takes 3.8 ms. (b) A ray marcher speeds up 3 times when rays are sorted by length. (c) 5,000 dispatches of 10 microseconds each take 400 ms in total. (d) Adding a 64-element local array makes an unrelated loop in the same shader half as fast. What would you try first in each?

#### Where to Go From Here

You now have the whole map: one instruction shared by 32 lanes, thousands of threads hiding the wait, a memory system fighting for every byte, and a crowd of specialists around the edge. Pick a corner and dig. Write a kernel and explain its time to within a factor of two. Add an operand cache or a second scheduler to PebbleGPU. Read tiny-gpu on a rainy afternoon. When the next GPU is announced, skip to the block diagram and ask the question that explains nearly all of them: *what were they tired of waiting for?*

## Appendix A: The GPU Designer's Cheat Sheet

### Formulas

| Job | Formula | Example |
| :--- | :--- | :--- |
| Peak FLOPS | lanes × 2 × clock | 21,760 × 2 × 2.407 GHz = 104.8 TFLOPS |
| Memory bandwidth | bus bits × rate per pin / 8 | 512 × 28 / 8 = 1,792 GB/s |
| Roofline cap | min(peak, bandwidth × intensity) | 1,792 × 1/12 = 149 GFLOPS |
| Knee of the roofline | peak / bandwidth | 104,800 / 1,792 ≈ 58 FLOPs per byte |
| Work in flight (Little's law) | throughput × latency | 1,792 GB/s × 500 ns = 896 KB |
| Speedup limit (Amdahl) | 1 / ((1 − p) + p/s) | p = 0.95, s = 40: 13.6× |
| Resident warps | min(slots, registers / registers needed) | min(16, 1536/120) = 12 |
| Divergent branch cost | cost of A + cost of B | 100 + 20 = 120 slots |
| Systolic product, N × N | 3N − 2 cycles | N = 16: 46 cycles |
| Poisson yield | e^(−area × D0) | 8 cm², 0.10: 44.9% |
| Dynamic power | activity × C × V² × f | 0.9 V, 0.9 f: 73% |
| Ring all-reduce, sent per GPU | 2 × (N − 1)/N × data | 8 GPUs, 10 GB: 17.5 GB |

### Who Calls It What

| Idea | NVIDIA | AMD | Intel | Apple |
| :--- | :--- | :--- | :--- | :--- |
| Shader core | SM | CU / WGP | Xe-core | GPU core |
| Warp | Warp (32) | Wave (32 or 64) | Sub-group (16 or 32) | SIMD-group (32) |
| Group | Thread block | Work-group | Work-group | Threadgroup |
| Scratchpad | Shared memory | LDS | SLM | Threadgroup memory |
| Matrix engine | Tensor Core | Matrix core / AI accelerator | XMX | Neural Accelerator |
| RT unit | RT Core | Ray accelerator | Ray tracing unit | Hardware ray tracing |
| Compute language | CUDA | HIP | SYCL | Metal |

### Number Formats

| Format | Sign / exponent / fraction bits | Largest | Use it for |
| :--- | :---: | ---: | :--- |
| FP64 | 1 / 11 / 52 | $1.8 \times 10^{308}$ | Science that needs it |
| FP32 | 1 / 8 / 23 | $3.4 \times 10^{38}$ | Default; positions, physics |
| FP16 | 1 / 5 / 10 | 65,504 | Colors, normals, inference |
| BF16 | 1 / 8 / 7 | $3.4 \times 10^{38}$ | Training |
| FP8 E5M2 | 1 / 5 / 2 | 57,344 | Gradients |
| FP8 E4M3 | 1 / 4 / 3 | 448 | Weights and activations |
| FP4 E2M1 | 1 / 2 / 1 | 6 | Weights, with a shared scale |

### Quick Diagnosis

| Sign | Suspect | First move |
| :--- | :--- | :--- |
| Faster when sorted | Divergence | Bin or sort the work |
| Same speed without the math | Memory | Fewer bytes per result |
| Faster at lower resolution, in proportion | Per-pixel cost | Look at the fragment shader |
| Same speed at any size | Submission overhead or CPU | Batch |
| Slower after adding a local array | Occupancy | Shrink live registers |
| Slower with more threads | Cache thrashing | Limit threads per core |
| Wrong only sometimes | Race | Barrier or atomic |

### Design Tricks and What They Buy

| Trick | Saves | Costs |
| :--- | :--- | :--- |
| SIMT | Instruction fetch and control | Divergence |
| Many resident warps | Idle time | Huge register files |
| Coalescing | Memory requests | Works only for neighbors |
| Tiling the frame | Off-chip traffic | A binning pass |
| Hierarchical Z | Shading hidden pixels | A little on-chip memory |
| Matrix engines | Register reads and instructions | Area that general code can't use |
| Low precision | Bits moved, multiplier area | Accuracy and range |
| HBM | Energy per bit | Packaging cost |
| Chiplets | Yield, mixed processes | Die-to-die links |

### Commands for This Guide's Code

| Job | Command (from the folder named) |
| :--- | :--- |
| Test the simulator | `code/toygpu`: `uv run --no-project --with numpy python -m unittest` |
| Run all toy experiments | `code/toygpu`: `uv run --no-project --with numpy python experiments.py` |
| Yield, roofline, formats | `code`: `python models.py` |
| Build the Mac benchmark | `code/metal`: `xcrun swiftc -O gpubench.swift -o gpubench` |
| Run one Mac experiment | `code/metal`: `./gpubench divergence` |
| Prove the arbiter, count gates | `code/rtl`: `uvx --from yowasp-yosys yowasp-yosys -q check.ys` |

## Appendix B: The Big Glossary

### A

- **Accelerator:** A processor specialized for one kind of work. Often used for AI chips, including GPUs without display outputs.
- **Accel-Sim:** An open research simulator that models NVIDIA-like GPUs in detail.
- **Adreno:** Qualcomm's family of mobile and laptop GPUs.
- **AIR (Apple Intermediate Representation):** The halfway form that Metal shaders are compiled to before the final GPU code.
- **AlexNet:** The 2012 image-recognition network, trained on two GPUs, that started the deep learning boom.
- **All-reduce:** A collective operation in which every GPU contributes data and all receive the combined result.
- **ALU (Arithmetic Logic Unit):** A circuit that does arithmetic and logic. One lane's worth of math hardware.
- **Amdahl's law:** The formula showing that the serial part of a program limits its total speedup.
- **AMP (AI Management Processor):** The RISC-V scheduling processor at the front of NVIDIA's Blackwell chips.
- **Anisotropic filtering:** Texture filtering that takes extra samples along the direction in which a surface is stretched.
- **API (Application Programming Interface):** The set of calls a program uses to talk to a library, driver or system.
- **Arbiter:** A circuit that picks one winner from several requests.
- **Array of structures (AoS):** Storing each object's fields together. Often poor for GPU coalescing.
- **ASTC (Adaptive Scalable Texture Compression):** A flexible compressed texture format, common on mobile and Apple devices.
- **Async compute:** Running compute work at the same time as graphics to use idle cores.
- **Atomic:** A read-modify-write operation that can't be interrupted by other threads.

### B

- **Backside power delivery:** Putting a chip's power wiring under the transistors so the top is free for signals.
- **Bandwidth:** Data moved per second.
- **Bank:** An independently accessible section of a memory or register file.
- **Barrier:** A point where threads or commands must wait for others to finish, often also making writes visible.
- **Barycentric coordinates:** Three weights that say where a point lies within a triangle.
- **BC7:** A block-compressed texture format used widely on desktop GPUs.
- **BF16 (Brain Floating Point, 16-bit):** A 16-bit format with FP32's range and less precision.
- **Bilinear filtering:** Blending the four nearest texels by distance.
- **Binning:** In tile-based rendering, sorting triangles by the screen tiles they touch.
- **Blackwell:** NVIDIA's GPU architecture announced in 2024 and used in the RTX 50 series.
- **Boost clock:** The clock speed a chip can reach when power and temperature allow.
- **Branch divergence:** When lanes in one warp need to follow different paths.
- **Bridge (silicon):** A small piece of silicon with fine wiring that joins two neighboring dies.
- **Bring-up:** The first testing of newly made silicon.
- **BVH (Bounding Volume Hierarchy):** A tree of boxes used to skip most ray–triangle tests.

### C

- **Cache:** Fast memory that automatically keeps recently used data.
- **Cache line:** The fixed-size block that a cache moves and stores.
- **Cache thrashing:** When data is evicted before it can be reused, so nearly every access misses.
- **CDNA:** AMD's data center GPU architecture family.
- **Chiplet:** One of several smaller dies that together make up a product.
- **Chips and Cheese:** A website known for detailed, measured analysis of processor architectures.
- **Clock gating:** Stopping the clock to idle circuits to save power.
- **Coalescing:** Merging the lanes' memory accesses to the same line into one request.
- **Coherence:** The guarantee that all caches agree about the value of an address.
- **Collective:** A communication pattern that involves a whole set of processors, such as all-reduce.
- **Command buffer:** A recorded list of work for the GPU.
- **Command processor:** The unit on the GPU that reads command buffers.
- **Compiler Explorer:** A free website (godbolt.org) that shows compiled machine code.
- **Compute bound:** Limited by arithmetic speed, not memory.
- **Constrained random simulation:** Testing hardware with huge numbers of random but legal inputs.
- **Cooperative matrix:** The Vulkan extension that exposes matrix engines to shaders.
- **Coverage:** A measure of how much of a design's behavior has been tested.
- **CoWoS (Chip on Wafer on Substrate):** TSMC's family of advanced packaging methods used with HBM.
- **CPU (Central Processing Unit):** The general-purpose processor, built for low latency.
- **Crescent Island:** Intel's code name for an Xe3P data center inference GPU.
- **CU (Compute Unit):** AMD's name for a shader core.
- **cuBLAS and cuDNN:** NVIDIA's libraries for matrix math and neural networks.
- **CUDA:** NVIDIA's platform for general computing on its GPUs.
- **CUDA core:** NVIDIA's name for one arithmetic lane.

### D

- **D0:** Average number of defects per unit area of wafer.
- **Dark silicon:** The part of a chip that must stay idle because there isn't enough power or cooling for everything.
- **Data parallel:** Giving every GPU a full copy of a model and different data. Compare *tensor*, *pipeline* and *expert parallel*, which split the model instead.
- **Delta color compression:** Lossless storage of pixel blocks as a base value plus differences.
- **Dennard scaling:** The old rule that smaller transistors used proportionally less power. It ended in the mid-2000s.
- **Denoising:** Turning a grainy image, often ray traced, into a clean one.
- **Depth buffer:** Storage for the distance of the nearest surface at each pixel. Also called a Z-buffer.
- **Die:** One rectangular piece of a silicon wafer.
- **Direct3D 12:** Microsoft's explicit graphics and compute API.
- **Dispatch:** A launch of compute threads. Also, the command that requests it.
- **Dispatcher:** The unit that splits a dispatch into groups and hands them to cores.
- **Divergence:** See *Branch divergence*.
- **DLSS (Deep Learning Super Sampling):** NVIDIA's family of neural upscaling and rendering features.
- **Doorbell:** A special address the CPU writes to announce new GPU work.
- **DRAM (Dynamic Random-Access Memory):** Dense memory used for main and graphics memory.
- **Driver:** Software that translates API calls into commands for one kind of hardware.
- **DVFS (Dynamic Voltage and Frequency Scaling):** Changing voltage and clock on the fly to manage power.
- **DXIL (DirectX Intermediate Language):** The halfway form of compiled HLSL shaders.
- **Dynamic Caching:** Apple's method of allocating on-chip shader memory as it's needed.

### E

- **E2M1, E4M3, E5M2:** Names of small number formats, giving their exponent (E) and fraction, or mantissa (M), bits.
- **Edge function:** A formula whose sign says which side of a triangle's edge a point is on.
- **Emulation (hardware):** Running an unfinished chip design on reconfigurable hardware.
- **EUV (Extreme Ultraviolet) lithography:** Printing chip features with very short-wavelength light.
- **Execution mask:** The bits that say which lanes are active.

### F

- **Fence:** A marker that signals when GPU work is complete. A *memory fence* instead controls the order in which writes become visible.
- **Fill rate:** Pixels that the ROPs can write per second.
- **Fill rule:** The tie-breaker for pixels exactly on an edge shared by two triangles.
- **Fine-grained multithreading:** Switching between threads or warps from cycle to cycle.
- **Fixed function:** Hardware that does one job and isn't programmable.
- **FlexRender:** Qualcomm's name for choosing between tiled and direct rendering.
- **Flip-flop:** A circuit that stores one bit from one clock cycle to the next.
- **FLOP and FLOPS:** One floating-point operation, and floating-point operations per second.
- **FMA (Fused Multiply-Add):** $a \times b + c$ in one instruction, rounded once. Counts as two operations.
- **Formal verification:** Proving mathematically that a design obeys a property.
- **Foundry:** A company that manufactures chips designed by others.
- **FP64, FP32, FP16, FP8, FP4:** Floating-point formats of 64, 32, 16, 8 and 4 bits.
- **FPGA (Field-Programmable Gate Array):** A chip whose logic can be reconfigured after it's made.
- **Fragment:** A candidate pixel produced by the rasterizer.
- **Fragment shader:** The program that computes a fragment's color. Also called a pixel shader.
- **Frame buffer:** The memory that holds the image being drawn.
- **Frame generation:** Creating extra displayed frames with a neural network or interpolation.
- **FSR (FidelityFX Super Resolution):** AMD's family of upscaling features.

### G

- **G80:** NVIDIA's 2006 chip that introduced unified shaders to its line and first ran CUDA.
- **Gate-all-around (GAA):** A transistor design in which the gate surrounds the channel on all sides.
- **GB202:** The largest consumer chip of NVIDIA's Blackwell generation.
- **GDDR (Graphics Double Data Rate):** Fast memory placed on the board around a GPU.
- **GeForce 256:** NVIDIA's 1999 product, the first marketed as a "GPU."
- **GPGPU (General-Purpose computing on GPUs):** Using GPUs for work other than graphics.
- **GPU (Graphics Processing Unit):** A throughput-oriented parallel processor, first built for graphics.
- **GPUOpen:** AMD's site of developer articles and tools.
- **Graphics Performance Analyzers:** Intel's graphics profiling tools.
- **Group:** In this guide, threads that share a scratchpad and can use barriers. Thread block, workgroup or threadgroup.
- **GTO (Greedy-Then-Oldest):** A scheduling policy that stays on one warp until it stalls, then takes the oldest ready one.

### H

- **Harvesting:** Selling chips with some faulty units switched off.
- **Hazard:** A reason an instruction must wait. A *data hazard* is a missing input; a *structural hazard* is a busy unit.
- **HBM (High Bandwidth Memory):** Stacked DRAM with a very wide interface, placed in the GPU's package.
- **Helios:** AMD's rack-scale AI system design.
- **Helper lane:** A pixel shaded only to complete a 2×2 quad. Its result is discarded.
- **Hidden surface removal:** Working out which surfaces are visible, so that only those are shaded.
- **Hierarchical Z (Hi-Z):** Coarse depth values used to reject whole blocks of hidden pixels.
- **High-NA EUV:** A newer EUV system with finer detail and a field half the size.
- **Hilbert curve:** A path through a grid that keeps neighbors close together.
- **HIP (Heterogeneous-computing Interface for Portability):** AMD's CUDA-like C++ programming interface.
- **HLSL (High-Level Shading Language):** Microsoft's shading language.
- **Hot Chips:** A yearly conference where chip designers present new products.
- **Hybrid bonding:** Joining dies by their copper pads directly, without solder.

### I

- **If-conversion:** A compiler's replacement of a short branch by computing both sides and selecting.
- **Immediate-mode renderer (IMR):** A GPU that shades and writes triangles as they arrive.
- **Independent Thread Scheduling:** NVIDIA's scheme of keeping a program counter for every thread.
- **Indirect command:** A draw or dispatch whose arguments come from GPU memory.
- **InfiniBand:** A fast network common in supercomputers and AI clusters.
- **Infinity Cache:** AMD's name for its large last-level GPU cache.
- **Instinct:** AMD's line of data center accelerators.
- **Instruments:** Apple's profiling application, part of Xcode.
- **Interposer:** A slab with fine wiring that connects dies side by side in a package.
- **IR (Intermediate Representation):** A program form between source code and machine code.
- **ISA (Instruction Set Architecture):** The instructions a processor understands.

### J

- **JEDEC:** The industry body that publishes memory standards, including HBM.

### K

- **Kernel:** A function that runs on the GPU across many threads. Unrelated to an operating system's kernel.
- **Khronos Group:** The industry group behind Vulkan, OpenCL, SYCL and SPIR-V.
- **Knee:** The corner of a roofline chart, where memory limits give way to math limits. Also called the balance point.

### L

- **L1, L2:** First- and second-level caches.
- **Lane:** One thread's position within a warp, and the hardware serving it.
- **Last-level cache:** The final cache before DRAM.
- **Latency:** How long one operation takes.
- **LDS (Local Data Share):** AMD's name for scratchpad memory.
- **LibreLane:** An open-source flow from RTL to chip layout, successor to OpenLane.
- **Little's law:** Items in flight = throughput × latency.
- **Load and store actions:** Instructions to a GPU about whether to read a render target at the start of a pass and keep it at the end.
- **LPDDR (Low-Power Double Data Rate):** Memory designed for phones and laptops.
- **LSU (Load/Store Unit):** Hardware that handles memory instructions.

### M

- **MAD (Multiply-Add):** PebbleGPU's multiply-add instruction. See *FMA*.
- **Mali:** Arm's family of GPU designs.
- **Mask:** See *Execution mask*. In manufacturing, a *mask* is instead the patterned plate used to print a chip layer.
- **Mask stack:** Saved execution masks for nested branches and loops.
- **Matrix engine:** A unit that multiplies small matrices. Tensor Core, XMX, Neural Accelerator.
- **Memory bound:** Limited by memory bandwidth, not math.
- **Mesh shader:** A programmable geometry stage that outputs small clusters of triangles.
- **Meshlet:** A small cluster of vertices and triangles.
- **Metal:** Apple's graphics and compute API.
- **Metal Shading Language:** The C++-based language for Metal shaders.
- **MetalFX:** Apple's upscaling framework.
- **MI455X:** AMD's 2026 Instinct accelerator, built on CDNA 5.
- **MIAOW:** An open GPU implementation based on AMD's Southern Islands instruction set.
- **Mipmap:** One of a series of pre-shrunk copies of a texture.
- **Mixture of experts:** A model that sends each input to only a few of its many sub-networks.
- **Morton order:** A Z-shaped ordering that keeps 2D neighbors close in memory.
- **Motion vector:** A record of how far a pixel's surface has moved since the last frame.
- **MPSGraph (Metal Performance Shaders Graph):** Apple's library for building and running tensor computations.
- **MSHR (Miss Status Holding Register):** A record of a cache miss that is still on its way.
- **Multisampling:** Storing several coverage and depth samples per pixel to smooth edges.
- **MX (Microscaling) formats:** Block formats in which small numbers share a scale. MXFP4 is one.

### N

- **N2, N3P, A16:** Names of TSMC manufacturing processes.
- **NaN (Not a Number):** The floating-point result of invalid operations such as 0/0.
- **Nanite:** Unreal Engine's system for drawing extremely detailed geometry.
- **Navi 48:** The AMD chip used in the Radeon RX 9070 XT.
- **Neural Accelerator:** Apple's name for the matrix engine in its M5-generation GPU cores.
- **Neural rendering:** Using neural networks to produce part of an image.
- **Node:** A generation of chip manufacturing process, such as N3 or N2. In a BVH, one box in the tree.
- **Normal value:** A floating-point number stored at full precision. Smaller *subnormal* values lose digits.
- **Nsight:** NVIDIA's family of profiling and debugging tools.
- **NumPy:** Python's standard library for arrays. PebbleGPU is built on it.
- **NVFP4:** NVIDIA's 4-bit block floating-point format.
- **NVLink and NVLink-C2C:** NVIDIA's high-speed links between GPUs, and between chips in one module.
- **Nyuzi:** An open, experimental GPU-like processor.

### O

- **Occupancy:** The number of warps resident on a core, often as a fraction of the maximum.
- **OCP (Open Compute Project):** The industry group that published the FP8 and MX specifications.
- **OpenCL:** A long-standing open standard for computing on many kinds of processors.
- **Operand cache:** A tiny store for recently read register values.
- **Operational intensity:** Arithmetic operations per byte moved to or from memory.
- **Overdraw:** Shading the same pixel more than once.

### P

- **PAM3 (Pulse Amplitude Modulation, 3-level):** Signaling with three voltage levels, used in GDDR7.
- **PCIe (Peripheral Component Interconnect Express):** The standard link between a CPU and add-in cards.
- **PebbleGPU:** This guide's toy GPU simulator.
- **Picojoule (pJ):** A trillionth of a joule. A nanojoule is a thousand of them.
- **Pipeline state:** A compiled bundle of shaders and settings, ready to run.
- **Place and route:** Deciding where a chip's cells and wires go.
- **Poisson yield model:** Yield = $e^{-A D_0}$, assuming randomly scattered defects.
- **Power gating:** Cutting power to idle circuits.
- **PowerVR:** Imagination's GPU family, which pioneered tile-based deferred rendering.
- **Predicate:** A true/false value per lane that controls branches or selects.
- **Predication:** Running both sides of a branch and keeping the right results.
- **Preemption:** Interrupting running work to run something else.
- **Program counter (PC):** The address of the next instruction.
- **PTX (Parallel Thread Execution):** NVIDIA's intermediate representation.
- **PyTorch:** A popular Python framework for machine learning.

### Q

- **Quad:** A 2×2 block of pixels shaded together.
- **Quantization:** Storing a model's numbers in fewer bits.
- **Queue:** An ordered channel for submitting GPU work.

### R

- **Race condition:** A bug in which the result depends on which thread gets there first.
- **Radeon:** AMD's consumer graphics brand.
- **Radeon GPU Analyzer and Radeon GPU Profiler:** AMD's tools for inspecting compiled shaders and measuring performance.
- **Rasterizer:** Hardware that finds which pixels a triangle covers.
- **Ray tracing:** Finding what rays of light hit in a scene.
- **RDNA:** AMD's gaming GPU architecture family.
- **Refit:** Updating a BVH's boxes without changing its structure.
- **Register file:** The storage for all registers on a core.
- **Render target:** An image that the GPU is drawing into.
- **RenderDoc:** A free, cross-vendor graphics frame debugger.
- **Reticle limit:** The largest area a chip-printing machine can expose at once.
- **Ring all-reduce:** An all-reduce in which each GPU passes data only to its neighbor.
- **RISC-V:** An open instruction set, used by Vortex and by control processors inside commercial GPUs.
- **ROCm:** AMD's open software platform for GPU computing.
- **Roofline model:** A chart of the best possible performance given math and memory limits.
- **ROP (Render Output Unit):** Hardware for final depth tests, blending and writing pixels.
- **Round-robin (RR):** Taking turns in a fixed order.
- **Row (DRAM):** The strip of a memory bank that is opened and buffered at one time.
- **RT unit:** Hardware that walks a BVH and tests for hits.
- **RTL (Register-Transfer Level):** A hardware description in terms of registers and the logic between them.
- **RTX:** NVIDIA's brand for GPUs with ray-tracing and Tensor Cores.
- **Rubin:** NVIDIA's 2026 data center GPU generation. *Vera* is its companion CPU.

### S

- **Scalar register:** A register that holds one value shared by a whole warp.
- **Scale-up and scale-out:** Tightly linking a small set of GPUs, and networking many such sets.
- **Scheduler:** Hardware that chooses which ready warp issues next.
- **Scoreboard:** The record of which registers are waiting for results.
- **Scratchpad:** Fast on-chip memory managed by the program.
- **SER (Shader Execution Reordering):** Regrouping threads so that similar work runs together.
- **ServeTheHome:** A website covering servers and data center chips.
- **SFU (Special Function Unit):** Hardware for reciprocals, roots, sines and similar.
- **Shader:** A program that runs on the GPU, originally to shade pixels.
- **Shader core:** This guide's name for the repeating processor block of a GPU.
- **Shader Model:** Microsoft's version number for HLSL features.
- **Signoff:** The final set of checks before manufacturing.
- **SIMD (Single Instruction, Multiple Data):** One instruction working on many data items.
- **SIMD-group:** Metal's name for a warp.
- **SIMT (Single Instruction, Multiple Threads):** SIMD hardware presented to the programmer as independent threads.
- **SKY130:** An older process with an openly published design kit.
- **Slab test:** The ray–box intersection method using pairs of parallel planes.
- **SLM (Shared Local Memory):** Intel's name for scratchpad memory.
- **SM (Streaming Multiprocessor):** NVIDIA's name for a shader core.
- **Special functions:** See *SFU*.
- **Spilling:** Moving registers to memory because there aren't enough.
- **SPIR-V:** Khronos's intermediate representation for shaders and kernels.
- **SRAM (Static Random-Access Memory):** Fast on-chip memory used for caches and registers.
- **sRGB:** The common color encoding for images. It must be converted to linear light before doing math.
- **Stencil (compute):** A calculation that updates each grid cell from its neighbors.
- **Stride:** The distance between consecutive accesses.
- **Structure of arrays (SoA):** Storing each field in its own array.
- **Super Power Rail:** TSMC's name for its backside power delivery.
- **Swift:** Apple's main programming language, used for the benchmark in Part 4.
- **Swizzle (texture):** To rearrange an image in memory so that 2D neighbors stay close.
- **SYCL:** A Khronos standard for single-source C++ on many kinds of processors.
- **Synthesis:** Converting RTL into logic gates.
- **SystemVerilog:** A widely used language for hardware design and verification.
- **Systolic array:** A grid of cells that pass data to their neighbors in rhythm.

### T

- **Tape-out:** Sending the finished design to the foundry.
- **TBDR (Tile-Based Deferred Rendering):** Tile-based rendering that resolves visibility before shading.
- **Temporal upscaling:** Building a high-resolution image from several lower-resolution frames.
- **Tensor Core:** NVIDIA's matrix engine.
- **Tessellation:** Splitting a surface into smaller triangles on the GPU.
- **Texel:** One pixel of a texture.
- **Texture unit:** Hardware that fetches, decompresses and filters image samples.
- **Thread:** One running instance of a kernel or shader.
- **Threadgroup memory:** Metal's name for scratchpad memory.
- **Throughput:** Work finished per second.
- **Tile memory:** On-chip storage for the screen tile being drawn.
- **Tiny Tapeout:** A program that puts many small designs on one shared chip.
- **tiny-gpu:** A minimal open GPU design made for learning.
- **TLB (Translation Lookaside Buffer):** A cache of virtual-to-physical address translations.
- **TOPS:** Trillions of operations per second, usually with 8-bit integers.
- **TPU (Tensor Processing Unit):** Google's family of machine learning chips.
- **Trilinear filtering:** Blending bilinear samples from two mipmap levels.
- **TSMC:** The Taiwanese foundry that makes chips for many GPU designers.
- **TSV (Through-Silicon Via):** A vertical connection through a die.

### U

- **UALink (Ultra Accelerator Link):** An open standard for links between accelerators.
- **Unified memory:** One memory, or one address space, shared by CPU and GPU.
- **Unified shader:** A core that runs every kind of shader.
- **Uniform:** The same for all lanes. The opposite is *varying*.
- **Unreal Engine:** A widely used game engine from Epic Games.
- **uv:** A fast tool for running Python and managing its packages.

### V

- **Vertex shader:** The program that positions each triangle corner.
- **Virtual memory:** The system that maps a program's addresses to physical memory.
- **Volta:** NVIDIA's 2017 architecture, the first with Tensor Cores.
- **Voodoo:** 3dfx's 1990s line of consumer 3D cards.
- **Vortex:** An open RISC-V GPU from university research.
- **Vulkan:** Khronos's explicit graphics and compute API.

### W

- **Wafer:** The round slice of silicon on which chips are made, usually 300 mm across.
- **Warp:** A group of threads that run in lockstep. AMD: wavefront. Apple: SIMD-group.
- **Warp slot:** The storage for one resident warp's state.
- **Watchdog:** A timer that resets a GPU that stops responding.
- **Wavefront (wave):** AMD's name for a warp.
- **WebGPU:** The web's modern graphics and compute API.
- **WGP (Workgroup Processor):** In AMD's RDNA, a pair of compute units that work together.
- **WGSL (WebGPU Shading Language):** WebGPU's shading language.
- **Work graph:** A Direct3D 12 feature that lets shaders launch other shaders.
- **Write-through:** A cache policy that sends every write on to the next level.

### X

- **Xcode:** Apple's development environment, which includes the Metal debugger.
- **Xe-core:** Intel's name for a shader core. Xe2 and Xe3P are architecture generations.
- **XeSS (Xe Super Sampling):** Intel's upscaling feature.
- **XMX (Xe Matrix Extensions):** Intel's matrix engines.

### Y

- **Yield:** The fraction of chips that work.
- **Yosys:** An open-source tool for hardware synthesis and formal proofs.

### Z

- **Z-buffer:** See *Depth buffer*.

## Appendix C: Where to Learn More

### Books

- ***General-Purpose Graphics Processor Architectures*** by Tor Aamodt, Wilson Fung and Timothy Rogers. Short, and the closest thing to a textbook on Part 2 of this guide. Read this one next.
- ***Computer Architecture: A Quantitative Approach*** by John Hennessy and David Patterson. The standard text for the whole field, with chapters on GPUs and domain-specific chips.
- ***Programming Massively Parallel Processors*** by Wen-mei Hwu, David Kirk and Izzat El Hajj. Learn CUDA and the hardware reasons behind good style at the same time.
- ***Real-Time Rendering*** by Tomas Akenine-Möller and coauthors. The reference on graphics techniques, including the pipeline in hardware.
- ***Physically Based Rendering*** by Matt Pharr, Wenzel Jakob and Greg Humphreys. Free online at pbr-book.org. Superb on ray tracing and BVHs.

### Papers Worth Your Evening

- **"Roofline: An Insightful Visual Performance Model"** by Williams, Waterman and Patterson (2009). Readable, and it changes how you think.
- **"Cache-Conscious Wavefront Scheduling"** by Rogers, O'Connor and Aamodt (2012). The thrashing experiment in Section 26, done properly.
- **"A Parallel Algorithm for Polygon Rasterization"** by Juan Pineda (1988). Edge functions, from the source.
- **"In-Datacenter Performance Analysis of a Tensor Processing Unit"** by Jouppi and colleagues (2017). Google's account of its first TPU.

### Official Documents

- **NVIDIA's architecture white papers and the CUDA C++ Programming Guide.** The white papers have marketing in them, but the unit counts and tables are the real source for spec-sheet facts.
- **AMD's GPUOpen articles and instruction set manuals.** GPUOpen's piece on occupancy is the clearest explanation of the topic from any vendor.
- **Intel's oneAPI GPU Optimization Guide.** Solid on threads, registers and sub-groups.
- **Apple's Metal documentation and developer videos.** The talks on the M3 and M5 GPU architectures explain dynamic caching and neural accelerators well.
- **Khronos specifications** for Vulkan, SPIR-V and SYCL, at khronos.org.

### Websites and Blogs

- **"A Trip Through the Graphics Pipeline 2011"** by Fabian Giesen. Old, and still the best walk through graphics hardware ever written for free.
- **Chips and Cheese.** Careful microbenchmarks and interviews with chip architects.
- **ServeTheHome.** Detailed coverage of data center hardware and chip conferences.
- **Hot Chips.** The yearly conference where vendors present new designs. Past slides are in its online archive.

### Video

- **Onur Mutlu's computer architecture lectures** on YouTube. Full university courses, including SIMD and GPU lectures.
- **Branch Education** on YouTube. Beautiful 3D animations of what's inside a graphics card.

### Open Hardware and Tools

- **tiny-gpu** (`adam-maj/tiny-gpu`), **Vortex** (`vortexgpgpu/vortex`), **MIAOW** and **Nyuzi**, all on GitHub. See Section 39 for a reading order.
- **Yosys, Verilator and cocotb.** Free synthesis, fast simulation, and hardware tests written in Python.
- **Tiny Tapeout.** Get your own small design onto real silicon.
- **Compiler Explorer.** Paste a kernel and read the machine code.

### Communities

- **r/GraphicsProgramming and r/chipdesign** on Reddit. The first is friendly to beginners; the second leans professional.
- **The Tiny Tapeout Discord.** Helpful people at every level who are actually shipping chips.

### Other Pro Enough Guides

- ***C*** and ***Python*** for the languages, ***Linear Algebra*** and ***3D Math & Transformations*** for the matrices, ***Building LLMs*** for the workload, ***Compiler Design*** for the software in between, and ***Electronics Fundamentals*** for the layer beneath. All at proenough.com/guides.

## Appendix D: Answers to the Try It Yourself Problems

**§1.** Yours will vary. If two GPUs are listed, one is probably built into the processor and the other is a separate card.

**§2.** Speedup is $1/(0.05 + 0.95/40) = 1/0.07375 \approx 13.6$. With an infinitely fast GPU it's $1/0.05 = 20$. Halving the serial part gives $1/(0.025 + 0.02375) \approx 20.5$, so that beats even an infinitely fast GPU.

**§3.** Each group needs 4 warps, because 100/32 rounds up. That's 128 lanes for 100 threads, so 28 are wasted per group and 280 in total. Use a multiple of 32, such as 128. Only the last group is then partly empty.

**§4.** (a) 100. (b) 120. (c) 20. In case (b), useful lane-slots are $1 \times 100 + 31 \times 20 = 720$ out of $120 \times 32 = 3{,}840$, or about 19%.

**§5.** 448.

**§6.** $256 \times 20 / 8 = 640$ GB/s. The rest depends on your GPU.

**§7.** $192 \times 256$ KB = 48 MB, more than a third of the size of the L2. The designers were worried about keeping enough threads resident to hide latency.

**§8.** The loop takes about $200 + 9 \times 4 = 236$ cycles and issues 10 instructions. To fill every cycle you need about $236/10 \approx 24$ warps.

**§9.** 256 KB is 65,536 four-byte registers. Shared by $64 \times 32 = 2{,}048$ threads, that's 32 each. At 100 registers per thread, a warp needs 3,200 registers, so 20 warps fit.

**§10.** As structures: 32 particles × 32 bytes = 1,024 bytes, or 8 lines. With the `x` values together: 128 bytes, or 1 line.

**§11.** $22 \times 10^{12} \times 8 / (8 \times 2048) \approx 10.7$ gigabits per second per pin, well above the base standard's 8.

**§12.** Two operations for 12 bytes (read `x`, read `y`, write `y`), so $I = 1/6$. The cap is $600/6 = 100$ GFLOPS, far below 13 TFLOPS. That's 50 billion elements per second. With 16-bit values, each element moves 6 bytes, so 100 billion elements per second. The gain comes from the smaller data, not the higher peak.

**§13.** Version A: 1 billion. Version B: about 15,259 groups × 256 bins ≈ 3.9 million, 256 times fewer. (Within a group, the threads still use atomics on the scratchpad, but those are much cheaper.)

**§14.** About 498 million pixels per second. The fill rate could cover that about 851 times over. Real frames involve many passes, overdraw, blending and wide formats, and memory bandwidth usually runs out first.

**§15.** At $P$: 4, 8 and 4, all positive, so it's inside. At $Q$: 12, −8 and 12, so it's outside. The three values at $P$ add up to 16, twice the triangle's area. Each corner's weight comes from the *opposite* edge: $A = 8/16 = 0.5$, $B = 4/16 = 0.25$, $C = 4/16 = 0.25$.

**§16.** $1/4 + 1/16 + \dots = 1/3$ extra. For the Morton index, the bits from lowest to highest are $x_0=1, y_0=1, x_1=0, y_1=1, x_2=1, y_2=0$, which gives 011011 in binary, or 27.

**§17.** $80 \times 45 = 3{,}600$ tiles. $32 \times 32 \times 8 = 8{,}192$ bytes, or 8 KB. With 4× multisampling, 32 KB.

**§18.** In $x$: enters at $t = 2$, leaves at 4. In $y$: enters at $2/0.5 = 4$, leaves at 6. The latest entry (4) equals the earliest exit (4), so the ray just touches the corner. The code's `<=` counts that as a hit. With $y$ from 1.5 to 3, it enters at 3 and leaves at 6. Since 3 < 4, it's a clear hit.

**§19.** $3 \times 16 - 2 = 46$ cycles. Useful work is $16^3 / (16^2 \times 46) \approx 35\%$. For 100 pairs: $46 + 99 \times 16 = 1{,}630$ cycles, and about 98% useful.

**§20.** Directly: 0.5, 2, 6 and 6 (9 is clipped to the maximum). With a scale of 1.5, the scaled values are 0.47, 1.6, 3.47 and 6. They round to 0.5, 1.5, 3 and 6, then return to 0.75, 2.25, 4.5 and 9. The largest is now exact. In FP16, 70 billion values take 140 GB; at 4.25 bits each, about 37 GB.

**§21.** One quarter of the pixels in each rendered frame, and half the frames, so one eighth. It shows 120 frames per second but still reads your input 60 times per second.

**§22.** Warp 0's second load was the third request to DRAM. The first two occupied the bus for cycles 0–3, so this one started at cycle 4 and returned at 204. The `ADD` needs both values.

**§23.** Inner `IF`: 00001100. Inner `ELSE`: 11110000. After the inner `ENDIF`: 11111100. Outer `ELSE`: 00000011.

**§24.** One warp: 42 cycles in the simulator, about 4 for each dependent instruction. Four warps: 48 cycles for four times the work, because their waits overlap perfectly.

**§25.** 1,024 threads × 3 words = 3,072 words, at 8 words per line = 384 lines.

**§26.** The hit rate jumps from 0% to 75%, DRAM lines fall to 512, and the time drops to 18,218 cycles. That beats every setting in the table, because now all 16 warps can hide latency *and* keep their data in cache.

**§27.** Four steps need 8 loads and 4 `MAD`s, plus 6 for overhead (three `ADD`s, compare, break and jump). That's 18 instead of 36, so at best a 2× speedup.

**§28.** With `shade_steps` of 1, the block takes 2,668 cycles against 2,804 (about 5% fewer). With 24, it takes 4,645 against 5,106 (about 9% fewer). The more each pixel costs, the more it hurts to leave lanes idle at the triangle's edge.

**§29.** Your numbers will differ. Tests limited by memory often suffer most, since video decoding and the display share the same memory.

**§30.** The add moves 1.2 GB, so it takes about $1.2/599 = 2.0$ milliseconds and is memory-bound. The second does $2 \times 10^{10}$ operations on 0.4 GB, an intensity of 50, past the knee at 22. It's compute-bound: $2 \times 10^{10} / 13.07 \times 10^{12} \approx 1.5$ milliseconds.

**§31.** One at a time: $1{,}000 \times 120$ microseconds = 120 milliseconds. All together: $100 + 20{,}000$ microseconds ≈ 20 milliseconds.

**§32.** Uniform: `scale`, `s`, `i` and `table[i]`. Varying: `id` and `x`. Since `table[3]` is the same for all lanes, one load per warp is enough.

**§33.** Each sends $2 \times 7/8 \times 10 = 17.5$ GB. At 50 GB/s that takes 350 milliseconds, longer than the 200 milliseconds of math, so communication dominates. At 1,800 GB/s it takes about 10 milliseconds.

**§34.** They're equal. B's power is $2 \times 0.7^2 \times 0.5 = 0.49$ of A's. B costs twice the silicon area for the lanes.

**§35.** For 600 mm²: $117.8 - 27.2 \approx 90$ dies, a yield of $e^{-0.6} = 54.9\%$, and about 49 good ones. For 300 mm²: $235.6 - 38.5 \approx 197$ dies, a yield of $e^{-0.3} = 74.1\%$, and about 146 good ones, enough for 73 products.

**§36.** $0.99^{18} \approx 83\%$, so about one package in six is scrapped along with everything on it. Test dies first, so you never bury a bad one among 17 good ones. The industry calls these "known good dies."

**§37.** Rubin: $50 \times 10^{15} / 22 \times 10^{12} \approx 2{,}270$ operations per byte. MI455X: about 1,720. Both are far higher than 58. But FP4 values are an eighth the size of FP32, and large matrix multiplications reuse each loaded value many times, so AI can use much of that math. Some AI work, such as generating text one token at a time, is still limited by bandwidth.

**§38.** `last - 1` is 0001, so `last | (last - 1)` is 0011 and `after` is 1100. `ready & after` is 1000, so `candidates` and `grant` are both 1000: warp 3 goes. Then `after` becomes 0000, so it wraps around to `ready`, whose lowest set bit is 0001: warp 0.

**§39.** At the time of writing, tiny-gpu runs one block's threads in step and finishes that block before starting another, waiting whenever memory is slow. So it isn't hiding latency. PebbleGPU switches among several resident warps while loads are in flight.

**§40.** (a) Memory-bound: reduce bytes moved or improve reuse. (b) Divergence from uneven loops: sort or compact the rays. (c) The dispatches contain only 50 milliseconds of work, so 350 is overhead: batch them. (d) Occupancy: the array raised the register count for the whole shader. Shrink it, move it to scratchpad memory, or split the shader.
