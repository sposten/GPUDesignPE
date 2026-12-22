"""Kernels for PebbleGPU, plus helpers that set up memory and check results."""
import numpy as np

# c[i] = a[i] + b[i]; three arrays of n words, one after another
def vecadd(n):
    return f"""
        LD   r1, tid, #0        ; a[i]
        LD   r2, tid, #{n}      ; b[i]
        ADD  r3, r1, r2
        ST   r3, tid, #{2*n}    ; c[i]
        EXIT
    """

# C = A x B, one thread per element of C. If b_transposed, B is stored column by
# column, so the inner loop reads neighboring words of B instead of leaping a row.
def matmul(n, b_transposed=False):
    b_first = "MUL r4, r2, #%d" % n if b_transposed else "MOV r4, r2"
    b_step = 1 if b_transposed else n
    return f"""
        DIV   r1, tid, #{n}
        FLOOR r1, r1            ; row i
        MOD   r2, tid, #{n}     ; column j
        MUL   r3, r1, #{n}      ; address of A[i][0]
        {b_first}               ; address of B[0][j]
        MOV   r5, #0            ; running sum
        MOV   r6, #0            ; k
        LOOP
          LD   r7, r3, #0
          LD   r8, r4, #{n*n}
          MAD  r5, r7, r8, r5
          ADD  r3, r3, #1
          ADD  r4, r4, #{b_step}
          ADD  r6, r6, #1
          SGE  p0, r6, #{n}
          BREAK p0
        ENDLOOP
        ST    r5, tid, #{2*n*n}
        EXIT
    """

# Two expensive paths. Thread t goes left when floor(t / run) is even.
def branchy(run, steps=8):
    left = "\n".join("MAD r3, r3, #1.01, #0.5" for _ in range(steps))
    right = "\n".join("MAD r3, r3, #0.99, #0.25" for _ in range(steps))
    return f"""
        DIV   r1, tid, #{run}
        FLOOR r1, r1
        MOD   r2, r1, #2
        MOV   r3, tid
        SEQ   p0, r2, #0
        IF p0
          {left}
        ELSE
          {right}
        ENDIF
        ST    r3, tid, #0
        EXIT
    """

# Each thread loops count[t] times (the counts are read from memory).
def varloop(n):
    return f"""
        LD   r1, tid, #0        ; my trip count
        MOV  r2, #0
        MOV  r3, #0
        LOOP
          SGE  p0, r2, r1
          BREAK p0
          MAD  r3, r3, #0.5, #1
          ADD  r2, r2, #1
        ENDLOOP
        ST   r3, tid, #{n}
        EXIT
    """

# Load one word, then do `mads` multiply-adds on it. Used for the roofline.
def intensity(mads, chains=4):
    body = "\n".join(f"MAD r{2 + k % chains}, r{2 + k % chains}, r1, #0.5" for k in range(mads))
    return f"""
        LD   r1, tid, #0
        {body}
        EXIT
    """

# One load per thread; neighboring threads read words `stride` apart.
def strided(stride):
    return f"""
        MUL  r1, tid, #{stride}
        LD   r2, r1, #0
        EXIT
    """

# Each warp walks its own block of `lines` lines, `passes` times.
def private_walk(lines, passes, lanes=8):
    return f"""
        DIV   r1, tid, #{lanes}
        FLOOR r1, r1            ; warp number
        MUL   r1, r1, #{(lines-1)*lanes}
        ADD   r1, r1, tid       ; my word in the warp's first line
        MOV   r5, #0
        MOV   r6, #0            ; pass
        LOOP
          MOV  r2, r1
          MOV  r3, #0           ; line within the block
          LOOP
            LD   r4, r2, #0
            ADD  r5, r5, r4
            ADD  r2, r2, #{lanes}
            ADD  r3, r3, #1
            SGE  p0, r3, #{lines}
            BREAK p0
          ENDLOOP
          ADD  r6, r6, #1
          SGE  p1, r6, #{passes}
          BREAK p1
        ENDLOOP
        EXIT
    """

# One thread per pixel. Three edge functions decide coverage; covered pixels
# compute a depth and an "expensive" shade. `tile` = (w, h) of a warp's footprint.
TRI = ((3.0, 1.0), (29.0, 5.0), (10.0, 15.0))
DEPTH = (0.2, 0.9, 0.5)

def raster(width, height, tile=(8, 1), shade_steps=6):
    (x0, y0), (x1, y1), (x2, y2) = TRI
    tw, th = tile
    area = (x1-x0)*(y2-y0) - (y1-y0)*(x2-x0)
    def edge(rd, ax, ay, bx, by):       # (bx-ax)*(y-ay) - (by-ay)*(x-ax)
        a, b = -(by-ay), (bx-ax)
        c = -(a*ax + b*ay)
        return f"MUL {rd}, r3, #{a}\nMAD {rd}, r4, #{b}, {rd}\nADD {rd}, {rd}, #{c}"
    shade = "\n".join("SQRT r10, r10" for _ in range(shade_steps))
    return f"""
        ; thread id -> pixel (x, y), walking tile by tile
        DIV   r1, tid, #{tw*th}
        FLOOR r1, r1            ; tile number
        MOD   r2, tid, #{tw*th} ; index inside the tile
        MOD   r3, r1, #{width//tw}
        MUL   r3, r3, #{tw}
        DIV   r4, r1, #{width//tw}
        FLOOR r4, r4
        MUL   r4, r4, #{th}
        MOD   r5, r2, #{tw}
        ADD   r3, r3, r5        ; x
        DIV   r5, r2, #{tw}
        FLOOR r5, r5
        ADD   r4, r4, r5        ; y
        MUL   r9, r4, #{width}
        ADD   r9, r9, r3        ; frame-buffer address
        ADD   r3, r3, #0.5      ; sample at the pixel center
        ADD   r4, r4, #0.5
        {edge('r6', x1, y1, x2, y2)}
        {edge('r7', x2, y2, x0, y0)}
        {edge('r8', x0, y0, x1, y1)}
        MIN   r10, r6, r7
        MIN   r10, r10, r8
        SGE   p0, r10, #0       ; inside if all three are >= 0
        IF p0
          MUL  r11, r6, #{DEPTH[0]/area}
          MAD  r11, r7, #{DEPTH[1]/area}, r11
          MAD  r11, r8, #{DEPTH[2]/area}, r11
          LD   r12, r9, #0      ; depth already in the buffer
          SLT  p1, r11, r12
          IF p1
            ADD  r10, r11, #1
            {shade}
            ST   r11, r9, #0
            ST   r10, r9, #{width*height}
          ENDIF
        ENDIF
        EXIT
    """
