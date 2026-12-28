# Formal Semantics and the Periodic Pipeline Cutoff Theorem

## Logical versus Physical Memory Footprints

Let $\sigma$ denote an address space with minimum physical bus transaction granularity $g_\sigma \ge 1$ and user-allocatable capacity $C_\sigma$ strictly bounded by physical capacity $P_\sigma$. Every memory operation $m$ guarded by path predicate $\Gamma(m)$ with byte offset $\alpha$ and logical transfer byte length $L$ induces two intervals:

$$\mathcal{F}_{\text{log}}(m) = [\alpha,\; \alpha + L), \qquad \mathcal{F}_{\text{phys}}(m) = [\alpha,\; \alpha + \text{AlignUp}(L, g_\sigma))$$

where $\text{AlignUp}(L, g) = L$ when explicit hardware tail padding is active and $\lceil L / g \rceil \cdot g$ otherwise. Soundness requires four universal invariants over all admissible dimension vectors $\vec{N}$, core coordinates $b$, thread coordinates $t$, and iteration vectors $\vec{i} \in \mathcal{D}(\vec{N})$:

1. **Capacity and Alignment Containment**: For on-chip spaces, $\Gamma(m) \implies 0 \le \alpha \land \alpha + \text{AlignUp}(L, g_\sigma) \le C_\sigma \land (\alpha \bmod a_m = 0)$, preventing silent intrusion into top-of-SRAM system-reserved regions $[C_\sigma, P_\sigma)$. For global tensors of total byte capacity $B_T(\vec{N})$, $\Gamma(m) \implies \mathcal{F}_{\text{phys}}(m) \subseteq [0, B_T(\vec{N}))$.
2. **Inter-Core Physical Write Disjointness**: For any concurrent blocks $b_1 \neq b_2$ and iteration vectors $\vec{i}_1, \vec{i}_2$ without global atomic or lock serialization, $\Gamma(m_w, b_1, \vec{i}_1) \land \Gamma(m', b_2, \vec{i}_2) \implies \mathcal{F}_{\text{phys}}(m_w, b_1, \vec{i}_1) \cap \mathcal{F}_{\text{phys}}(m', b_2, \vec{i}_2) = \emptyset$.
3. **Narrow Bit-Width Non-Overflow**: Every $w$-bit integer sub-expression $e$ widened into address arithmetic or truncated into an unsigned hardware control field must satisfy $\Gamma(e) \implies e \in [-2^{w-1}, 2^{w-1}-1]$ (signed) or $e \in [0, 2^w - 1]$ (unsigned).
4. **Host-to-Device Dispatch and Frame Envelope Containment**: Every launch-descriptor grid axis $G_d(\vec{N})$ marshaled into a $w_d$-bit dispatch field must satisfy $1 \le G_d(\vec{N}) \le \text{MaxInt}(w_d)$, and every host scalar or tiling-structure field $S_k(\vec{N})$ marshaled across a $w_k$-bit call boundary must lie within its signed or unsigned $w_k$-bit representable interval prior to device entry.

## Dynamic-Instance Synchronization and Periodic Pipeline Cutoff

Consider a structured accelerator program with concurrent hardware units $\mathcal{U}$ and synchronization channels $\mathcal{C}$, where each channel $c \in \mathcal{C}$ has arrival multiplicity $A_c \ge 1$ and counter capacity $K_c \ge 1$. Along any concrete dimension valuation $\vec{N}$, unrolling the loop nest in lexicographic execution order yields a finite sequence of enabled dynamic signal instances $S_c(0), S_c(1), \dots$ and dynamic wait instances $W_c(0), W_c(1), \dots$ on each channel $c$.

- **Dynamic Conservation Law**: Channel $c$ is free of terminal signal leaks and unfulfilled wait deadlocks if and only if $|S_c(\vec{N})| = A_c \cdot |W_c(\vec{N})|$ across all admissible $\vec{N}$.
- **Instance-Matched Happens-Before Relation**: Let $\prec_{\text{po}}$ order consecutive dynamic events on the same unit $u \in \mathcal{U}$, let $\prec_{\text{bo}}$ order barrier-synchronized unit sets, and let $\prec_{\text{so}}$ connect $S_c(m) \prec_{\text{so}} W_c(\lfloor m / A_c \rfloor)$ for every $0 \le m < |S_c(\vec{N})|$. Define $\prec_{\text{hb}} = (\prec_{\text{po}} \cup \prec_{\text{so}} \cup \prec_{\text{bo}})^+$.
- **Deadlock, Capacity, and Visibility Conditions**:
  1. The relation $\prec_{\text{hb}}$ is irreflexive (acyclic).
  2. For every $m$ with $m + A_c \cdot K_c < |S_c(\vec{N})|$, $W_c(\lfloor m / A_c \rfloor) \prec_{\text{hb}} S_c(m + A_c \cdot K_c)$, guaranteeing the hardware semaphore counter never exceeds $K_c$.
  3. Every pair of conflicting dynamic memory accesses $(e_1, e_2)$ on shared on-chip storage across distinct units (or distinct threads within a warp group) satisfies $(e_1 \prec_{\text{hb}} e_2 \lor e_2 \prec_{\text{hb}} e_1)$ whenever $\mathcal{F}_{\text{phys}}(e_1) \cap \mathcal{F}_{\text{phys}}(e_2) \neq \emptyset$, with mandatory datapath coherence primitives ordered along the separating path when required by the hardware specification.

**Periodic Pipeline Cutoff Theorem**: Let a software-pipelined loop have prologue peel depth $P$, ring-buffer modulus $S \ge 1$, semaphore capacity $K_c \ge 1$, and epilogue drain depth $E$, where all slot indices and guards inside the steady-state body are periodic functions of $i \bmod S$ and affine bounds on $i$. Then the dynamic event family satisfies conservation, acyclicity, counter-capacity safety, and cross-iteration buffer-reuse ordering for all trip counts $T \in \mathbb{N}_{\ge 1}$ if and only if it holds for every concrete trip count $T \in [1,\; P + 2S + E + 1]$ and its symbolic path guards preserve signal-wait symmetry over unbounded $\vec{N}$.
