import math
import time
import streamlit as st
import matplotlib.pyplot as plt

EPS = 1e-9

# ========== TAHAP 1: ALGORITMA MANUAL ==========
def kali(A, B):
    hasil = [[0] * len(B[0]) for _ in range(len(A))]
    for i in range(len(A)):
        for j in range(len(B[0])):
            for k in range(len(B)):
                hasil[i][j] += A[i][k] * B[k][j]
    return hasil

def tambah(A, B):
    return [[A[i][j] + B[i][j] for j in range(len(A[0]))] for i in range(len(A))]

def skalar(k, A):
    return [[k * v for v in baris] for baris in A]

def transpose(A):
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]

def det2(A):
    return A[0][0] * A[1][1] - A[0][1] * A[1][0]

def rref(M):
    """Gauss-Jordan (OBE) pada matriks 2 baris. Pivot hanya di 2 kolom pertama."""
    M = [baris[:] for baris in M]
    langkah, r = [], 0
    for k in range(2):
        if r == 2:
            break
        p = max(range(r, 2), key=lambda i: abs(M[i][k]))  # pivoting
        if abs(M[p][k]) < EPS:
            continue
        if p != r:
            M[r], M[p] = M[p], M[r]
            langkah.append((f"Tukar B{r+1} dan B{p+1}", [x[:] for x in M]))
        f = M[r][k]
        M[r] = [v / f for v in M[r]]
        langkah.append((f"B{r+1} dibagi {f:g}", [x[:] for x in M]))
        for i in range(2):
            if i != r and abs(M[i][k]) > EPS:
                f = M[i][k]
                M[i] = [u - f * v for u, v in zip(M[i], M[r])]
                langkah.append((f"B{i+1} - ({f:g}) x B{r+1}", [x[:] for x in M]))
        r += 1
    return M, langkah

def rank2(R):
    return sum(1 for b in R if abs(b[0]) > EPS or abs(b[1]) > EPS)

def eigen2(A):
    """Akar persamaan karakteristik: λ² - tr(A)λ + det(A) = 0"""
    (a, b), (c, d) = A
    D = (a + d) ** 2 - 4 * det2(A)
    if D < -EPS:
        return []  # eigenvalue kompleks
    akar = math.sqrt(max(D, 0))
    lambdas = [(a + d + akar) / 2]
    if akar > EPS:
        lambdas.append((a + d - akar) / 2)
    pasangan = []
    for l in lambdas:
        if abs(b) > EPS:
            pasangan.append((l, [b, l - a]))
        elif abs(c) > EPS:
            pasangan.append((l, [l - d, c]))
        else:  # matriks diagonal
            if abs(a - l) < EPS:
                pasangan.append((l, [1, 0]))
            if abs(d - l) < EPS:
                pasangan.append((l, [0, 1]))
    return pasangan

# ========== FUNGSI TAMPILAN ==========
def teks(M):
    return "\n".join("[ " + "  ".join(f"{v + 0:8.3f}" for v in b) + " ]" for b in M)

def gambar(bangun, panah=(), batas=None):
    fig, ax = plt.subplots(figsize=(6, 6))
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    semua = [1]
    for P, label, warna in bangun:
        x, y = P[0] + P[0][:1], P[1] + P[1][:1]
        ax.fill(x, y, color=warna, alpha=0.15)
        ax.plot(x, y, color=warna, linewidth=2, label=label)
        semua += x + y
    for v, warna, label in panah:
        ax.quiver(0, 0, v[0], v[1], angles="xy", scale_units="xy", scale=1, color=warna, label=label)
        semua += v
    batas = batas or max(abs(v) for v in semua) + 1
    ax.set_xlim(-batas, batas)
    ax.set_ylim(-batas, batas)
    ax.set_aspect("equal")
    ax.grid(color="#888888", alpha=0.2)
    ax.axhline(0, color="#888888", linewidth=1)
    ax.axvline(0, color="#888888", linewidth=1)
    ax.tick_params(colors="#888888", length=0)
    for sisi in ax.spines.values():
        sisi.set_visible(False)
    ax.legend(loc="upper right", frameon=False, labelcolor="#888888")
    st.pyplot(fig)
    plt.close(fig)

# ========== TAHAP 2: INPUT BANGUN ==========
st.set_page_config(page_title="Simulator Transformasi 2D", layout="centered")
st.title("Simulator Transformasi 2D")
st.caption("Atur gambar dan gerakan di panel samping.")

n = st.session_state.get("n", 0)  # ganti n = semua input kembali ke awal

bentuk = {
    "Rumah": [[1, 4, 4, 2.5, 1], [1, 1, 3, 4.5, 3]],
    "Panah": [[1, 3, 3, 5, 3, 3, 1], [2, 2, 1, 2.5, 4, 3, 3]],
    "Segitiga": [[1, 3, 1], [1, 1, 2]],
    "Persegi": [[1, 3, 3, 1], [1, 1, 3, 3]],
    "Huruf F": [[1, 1, 3, 3, 2, 2, 3, 3, 2, 2], [1, 5, 5, 4, 4, 3.5, 3.5, 2.5, 2.5, 1]],
}

with st.sidebar:
    st.subheader("Gambar")
    nama = st.selectbox("Gambar", list(bentuk) + ["Buat sendiri"], key=f"bgn{n}", label_visibility="collapsed")
    if nama in bentuk:
        P = bentuk[nama]
    else:
        isi = st.text_area("Titik sudut (x,y), satu titik per baris", "0,0\n3,0\n1,2", key=f"titik{n}")
        try:
            titik = [[float(v) for v in baris.split(",")] for baris in isi.strip().splitlines()]
            if not titik or any(len(t) != 2 or not all(map(math.isfinite, t)) for t in titik):
                raise ValueError
        except ValueError:
            st.error("Format titik salah. Contoh: 1,2 (desimal pakai titik).")
            st.stop()
        P = transpose(titik)

    # ========== TAHAP 3: TRANSFORMASI ==========
    st.subheader("Gerakan")
    jenis = st.radio("Gerakan", ["Putar", "Cermin", "Perbesar/kecil", "Miringkan", "Atur sendiri"],
                     key=f"jns{n}", label_visibility="collapsed")
    t = 0
    if jenis == "Putar":
        t = math.radians(st.slider("Sudut putar (derajat)", -180, 180, 90, key=f"sdt{n}"))
        A = [[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]
    elif jenis == "Cermin":
        sumbu = st.radio("Cermin terhadap", ["Sumbu Y", "Sumbu X", "Garis y = x"], horizontal=True, key=f"cmn{n}")
        A = {"Sumbu X": [[1, 0], [0, -1]], "Sumbu Y": [[-1, 0], [0, 1]], "Garis y = x": [[0, 1], [1, 0]]}[sumbu]
    elif jenis == "Perbesar/kecil":
        sx = st.slider("Lebar (kali)", 0.0, 3.0, 2.0, 0.1, key=f"sx{n}")
        sy = st.slider("Tinggi (kali)", 0.0, 3.0, 2.0, 0.1, key=f"sy{n}")
        A = [[sx, 0], [0, sy]]
    elif jenis == "Miringkan":
        kx = st.slider("Miring mendatar", -2.0, 2.0, 1.0, 0.1, key=f"kx{n}")
        ky = st.slider("Miring tegak", -2.0, 2.0, 0.0, 0.1, key=f"ky{n}")
        A = [[1, kx], [ky, 1]]
    else:
        st.caption("Isi matriks 2×2: baris atas a b, baris bawah c d.")
        k1, k2 = st.columns(2)
        a = k1.number_input("a", value=1.0, key=f"a{n}")
        b = k2.number_input("b", value=2.0, key=f"b{n}")
        c = k1.number_input("c", value=2.0, key=f"c{n}")
        d = k2.number_input("d", value=4.0, key=f"d{n}")
        A = [[a, b], [c, d]]
    A = [[round(v, 10) + 0 for v in baris] for baris in A]
    H = kali(A, P)
    det = det2(A)
    mulai = st.button("Mainkan animasi", type="primary", use_container_width=True, key=f"anim{n}")
    if st.button("Ulang dari awal", use_container_width=True):
        st.session_state["n"] = n + 1
        st.rerun()

with st.container():
    layar = st.empty()
    frames = [H]
    if mulai:
        frames = []
        for i in range(21):
            s = i / 20
            if jenis == "Putar":
                M = [[math.cos(s * t), -math.sin(s * t)], [math.sin(s * t), math.cos(s * t)]]
            else:  # M = (1 - s) I + s A
                M = tambah(skalar(1 - s, [[1, 0], [0, 1]]), skalar(s, A))
            frames.append(kali(M, P))
    tetap = max(abs(v) for F in frames + [P] for baris in F for v in baris) + 1
    for F in frames:
        with layar.container():
            gambar([(P, "Awal", "#7a8aa0"), (F, "Hasil", "#d9734e")], batas=tetap)
        if mulai:
            time.sleep(0.05)
    if abs(det) < EPS:
        st.write("Gambar menjadi gepeng (garis atau titik), jadi tidak bisa dikembalikan.")
    else:
        balik = " dan gambarnya terbalik seperti di cermin" if det < 0 else ""
        st.write(f"Luas gambar menjadi **{abs(det):g} kali** semula{balik}.")

st.divider()
st.subheader("Perhitungan")
st.latex(rf"A = \begin{{bmatrix}} {A[0][0]:g} & {A[0][1]:g} \\ {A[1][0]:g} & {A[1][1]:g} \end{{bmatrix}}, \quad \det(A) = {det:g}")
tab2, tab3, tab4, tab5 = st.tabs(["Dasar Matriks", "OBE & SPL", "Ruang Vektor", "Eigen"])

# ========== TAHAP 4: DASAR MATRIKS ==========
with tab2:
    st.write(f"P (koordinat) berordo 2 x {len(P[0])}. Elemen baris 1 kolom 1 = {P[0][0]:g}")
    st.code("P =\n" + teks(P))
    st.code("H = A x P =\n" + teks(H))
    st.code("Transpose P =\n" + teks(transpose(P)))
    k = st.number_input("Skalar k", value=2.0, key=f"k{n}")
    st.code("k x P =\n" + teks(skalar(k, P)))
    tx = st.number_input("Geser arah x", value=1.0, key=f"tx{n}")
    ty = st.number_input("Geser arah y", value=1.0, key=f"ty{n}")
    T = [[tx] * len(P[0]), [ty] * len(P[0])]
    st.code("P + T (penjumlahan) =\n" + teks(tambah(P, T)))

# ========== TAHAP 5: OBE DAN SPL ==========
with tab3:
    st.subheader("OBE pada A (mencari rank)")
    R, langkah = rref(A)
    st.code(teks(A))
    for ket, M in langkah:
        st.write(ket)
        st.code(teks(M))
    st.write(f"Rank = {rank2(R)} (dimensi hasil transformasi)")

    st.subheader("SPL: kalau tahu titik hasil, di mana titik asalnya?")
    b1 = st.number_input("b1 (x hasil)", value=-1.0, key=f"b1{n}")
    b2 = st.number_input("b2 (y hasil)", value=1.0, key=f"b2{n}")
    awal = [[A[0][0], A[0][1], b1], [A[1][0], A[1][1], b2]]
    R, langkah = rref(awal)
    st.write("Matriks augmented [A | b]:")
    st.code(teks(awal))
    for ket, M in langkah:
        st.write(ket)
        st.code(teks(M))
    if any(abs(r[0]) < EPS and abs(r[1]) < EPS and abs(r[2]) > EPS for r in R):
        st.error("Tidak ada solusi.")
    elif rank2(R) < 2:
        st.warning("Solusi tak hingga banyaknya.")
    else:
        st.success(f"Solusi tunggal: x = {R[0][2]:g}, y = {R[1][2]:g}")

# ========== TAHAP 6: RUANG VEKTOR ==========
with tab4:
    Ae1 = [A[0][0], A[1][0]]
    Ae2 = [A[0][1], A[1][1]]
    st.write(f"A·e1 = ({Ae1[0]:g}, {Ae1[1]:g}), A·e2 = ({Ae2[0]:g}, {Ae2[1]:g})")
    c1 = st.slider("c1", -3.0, 3.0, 1.0, key=f"c1{n}")
    c2 = st.slider("c2", -3.0, 3.0, 1.0, key=f"c2{n}")
    hasil = [c1 * Ae1[0] + c2 * Ae2[0], c1 * Ae1[1] + c2 * Ae2[1]]
    st.write(f"Kombinasi linier: c1·Ae1 + c2·Ae2 = ({hasil[0]:g}, {hasil[1]:g})")
    r = rank2(rref(A)[0])
    st.write("Ae1 dan Ae2 " + ("bebas linier." if r == 2 else "bergantung linier."))
    st.write("Span: " + ["hanya titik nol", "sebuah garis", "seluruh bidang R²"][r])
    gambar([], [([1, 0], "gray", "e1"), ([0, 1], "silver", "e2"), (Ae1, "blue", "Ae1"),
                (Ae2, "green", "Ae2"), (hasil, "red", "kombinasi")])

# ========== TAHAP 7: EIGEN ==========
with tab5:
    st.latex(r"\lambda^2 - tr(A)\,\lambda + \det(A) = 0")
    pasangan = eigen2(A)
    if not pasangan:
        st.warning("Eigenvalue kompleks: tidak ada arah nyata yang tetap.")
    for i, (l, v) in enumerate(pasangan, 1):
        Av = [baris[0] for baris in kali(A, [[v[0]], [v[1]]])]
        lv = [l * v[0], l * v[1]]
        st.write(f"λ{i} = {l:.4g}, v{i} = ({v[0]:.4g}, {v[1]:.4g})")
        st.write(f"A·v = ({Av[0]:.4g}, {Av[1]:.4g}) dan λ·v = ({lv[0]:.4g}, {lv[1]:.4g})")
        if all(math.isclose(x, y, abs_tol=1e-6) for x, y in zip(Av, lv)):
            st.success("Terverifikasi: A·v = λ·v")
        gambar([], [(Av, "red", "A·v"), (v, "blue", "v")])