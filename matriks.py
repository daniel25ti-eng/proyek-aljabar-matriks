import json
import math
import matplotlib.pyplot as plt
import streamlit as st
import streamlit.components.v1 as components

# ################ LOGIKA MATEMATIKA ################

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

# ========== MATRIKS HOMOGEN 3x3 ==========
I3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]

def translasi(tx, ty):
    return [[1, 0, tx], [0, 1, ty], [0, 0, 1]]

def linier(A):
    return [[A[0][0], A[0][1], 0], [A[1][0], A[1][1], 0], [0, 0, 1]]

def di_pusat(M, px, py):
    """T(p) · M · T(-p): transformasi terhadap titik pusat p"""
    return kali(translasi(px, py), kali(M, translasi(-px, -py)))

def matriks_langkah(op, s=1.0):
    """Matriks satu langkah; s = 0..1 dipakai untuk animasi."""
    jenis, v = op["jenis"], op["v"]
    if jenis == "Translasi":
        return translasi(s * v[0], s * v[1])
    if jenis == "Rotasi":
        t = math.radians(s * v[0])
        return di_pusat(linier([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]), v[1], v[2])
    if jenis == "Dilatasi":
        k = 1 + s * (v[0] - 1)
        return di_pusat(linier([[k, 0], [0, k]]), v[1], v[2])
    A = [[v[0], v[1]], [v[2], v[3]]]  # refleksi, shear, kustom
    return linier(tambah(skalar(1 - s, [[1, 0], [0, 1]]), skalar(s, A)))

def terapkan(M, titik):
    """titik = [(x, y), ...] diubah dengan perkalian M x [x y 1]^T"""
    H = kali(M, [[p[0] for p in titik], [p[1] for p in titik], [1] * len(titik)])
    return [[round(x, 3), round(y, 3)] for x, y in zip(H[0], H[1])]

# ################ TAMPILAN ################

st.set_page_config(page_title="Garasi Transformasi 2D", layout="centered")

# ========== KENDARAAN (tampak samping, satuan koordinat) ==========
def roda(cx, r):
    return [(cx + r * math.cos(i * math.pi / 8), 1.05 + r * math.sin(i * math.pi / 8)) for i in range(16)]

BODI = {  # badan, kaca
    "Sedan": ([(1,1.4),(1,2.3),(2.2,2.5),(3,3.4),(5,3.4),(6,2.5),(7,2.3),(7,1.4)],
              [[(2.5,2.5),(3.15,3.2),(3.9,3.2),(3.9,2.5)],[(4.1,2.5),(4.1,3.2),(4.9,3.2),(5.6,2.5)]], "#3b82f6"),
    "Sports car": ([(1,1.4),(1,2.4),(1.4,2.5),(1.3,2.8),(2,2.7),(3.4,3),(4.6,2.95),(5.6,2.3),(7,1.9),(7.2,1.4)],
              [[(3,2.45),(3.6,2.85),(4.5,2.8),(5.2,2.35)]], "#ef4444"),
    "SUV": ([(1,1.4),(1,3.6),(1.4,3.9),(5,3.9),(5.9,2.8),(7,2.6),(7,1.4)],
              [[(1.4,2.8),(1.4,3.6),(3,3.6),(3,2.8)],[(3.2,2.8),(3.2,3.6),(4.8,3.6),(5.5,2.8)]], "#10b981"),
    "Pickup truck": ([(0.6,1.4),(0.6,2.6),(3.6,2.6),(3.6,3.8),(5.2,3.8),(6,2.7),(7.2,2.5),(7.2,1.4)],
              [[(3.9,2.8),(3.9,3.5),(5,3.5),(5.5,2.8)]], "#f59e0b"),
}

def mobil(nama):
    badan, kaca, warna = BODI[nama]
    bagian = [(badan, warna)] + [(k, "#bfe3ff") for k in kaca]
    ujung = max(x for x, y in badan)
    awal_x = min(x for x, y in badan)
    bagian.append(([(awal_x,1.9),(awal_x+0.25,1.9),(awal_x+0.25,2.25),(awal_x,2.25)], "#ff4d4d"))
    bagian.append(([(awal_x-0.1,1.4),(ujung+0.1,1.4),(ujung+0.1,1.65),(awal_x-0.1,1.65)], "#334155"))
    bagian.append(([(4.2,2.15),(4.65,2.15),(4.65,2.27),(4.2,2.27)], "#1e293b"))
    bagian.append(([(ujung-0.3,1.8),(ujung,1.8),(ujung,2.1),(ujung-0.3,2.1)], "#fff3a0"))
    for cx in (2.2, 5.8):
        bagian += [(roda(cx, 0.65), "#111418"), (roda(cx, 0.38), "#c9d1dc")]
        for i in range(5):  # jari-jari velg
            t = i * 2 * math.pi / 5
            bagian.append(([(cx, 1.05), (cx + 0.36*math.cos(t-0.18), 1.05 + 0.36*math.sin(t-0.18)),
                            (cx + 0.36*math.cos(t+0.18), 1.05 + 0.36*math.sin(t+0.18))], "#475569"))
        bagian.append((roda(cx, 0.1), "#e2e8f0"))
    return bagian

def bulat(cx, cy, rx, ry=None):
    ry = ry or rx
    return [(cx + rx*math.cos(i*math.pi/10), cy + ry*math.sin(i*math.pi/10)) for i in range(20)]

def kotak(x1, y1, x2, y2):
    return [(x1,y1),(x2,y1),(x2,y2),(x1,y2)]

BENDA = {
    "Pesawat": [([(1,2.6),(2,3),(6,3),(7,2.5),(6,2),(2,2)], "#e2e8f0"), ([(3.5,3),(2.6,4.8),(3.4,4.8),(5,3)], "#3b82f6"),
                ([(3.5,2),(2.6,0.4),(3.4,0.4),(5,2)], "#3b82f6"), ([(1,2.6),(0.8,4),(1.5,4),(2.2,3)], "#ef4444")]
               + [(kotak(x,2.4,x+0.4,2.75), "#38bdf8") for x in (3, 3.7, 4.4, 5.1)],
    "Roket": [([(2,1.8),(1,0.8),(2,3)], "#ef4444"), ([(4,1.8),(5,0.8),(4,3)], "#ef4444"),
              ([(2,1.5),(4,1.5),(4,4),(3,5.8),(2,4)], "#e2e8f0"), (bulat(3,3.6,0.5), "#38bdf8"),
              ([(2.3,1.5),(3,0.2),(3.7,1.5)], "#f59e0b")],
    "Ikan": [([(2,2.5),(0.8,3.8),(0.8,1.2)], "#f97316"), (bulat(3.8,2.5,2.1,1.3), "#fb923c"),
             ([(3,3.6),(3.8,4.5),(4.6,3.6)], "#f97316"), (bulat(4.9,2.9,0.35), "#ffffff"), (bulat(5,2.9,0.15), "#111418")],
    "Pohon": [(kotak(2.6,1,3.4,3), "#92400e"), (bulat(2,3.6,1.2), "#16a34a"), (bulat(4,3.6,1.2), "#16a34a"),
              (bulat(3,4.6,1.4), "#22c55e")] + [(bulat(x,y,0.22), "#ef4444") for x, y in ((2.2,3.6),(3.6,4.9),(4.1,3.4))],
    "Kucing": [([(4.6,1.2),(6,1.6),(6,3.4),(5.6,3.4),(5.5,2),(4.6,1.8)], "#f59e0b"), (bulat(3.5,2,1.4,1.2), "#fbbf24"),
               ([(2.4,4.2),(2.5,5.4),(3.2,4.7)], "#f59e0b"), ([(3.8,4.7),(4.5,5.4),(4.6,4.2)], "#f59e0b"), (bulat(3.5,3.8,1.2,1.1), "#fbbf24"),
               (bulat(3,4,0.2), "#111418"), (bulat(4,4,0.2), "#111418"), ([(3.3,3.55),(3.7,3.55),(3.5,3.3)], "#ec4899")],
    "Rumah": [(kotak(1,1,5,3.5), "#fde68a"), ([(0.6,3.5),(3,5.6),(5.4,3.5)], "#dc2626"), (kotak(2.5,1,3.5,2.6), "#92400e"),
              (kotak(1.4,2,2.2,2.8), "#38bdf8"), (kotak(3.8,2,4.6,2.8), "#38bdf8")],
}

BENTUK = {
    "Rumah": [(1,1),(4,1),(4,3),(2.5,4.5),(1,3)],
    "Segitiga": [(1,1),(3,1),(1,2)],
    "Persegi": [(1,1),(3,1),(3,3),(1,3)],
    "Huruf F": [(1,1),(2,1),(2,2.5),(3,2.5),(3,3.5),(2,3.5),(2,4),(3.5,4),(3.5,5),(1,5)],
}

# ========== STATE ==========
ss = st.session_state
ss.setdefault("riwayat", [])
ss.setdefault("redo", [])
ss.setdefault("n", 0)
n = ss["n"]

def terap(op):
    ss["riwayat"].append(op)
    ss["redo"] = []

def undo():
    if ss["riwayat"]:
        ss["redo"].append(ss["riwayat"].pop())

def redo():
    if ss["redo"]:
        ss["riwayat"].append(ss["redo"].pop())

def reset():
    ss["riwayat"], ss["redo"] = [], []
    ss["n"] += 1

# ========== SIDEBAR ==========
def putar_ulang():
    ss["main"] = ss.get("main", 0) + 1

with st.sidebar:
    st.subheader("Gambar")
    seksi = st.radio("Seksi", ["Benda asli", "Bentuk dasar"], horizontal=True, key=f"seksi{n}", label_visibility="collapsed")
    daftar = {**BENDA, **BODI} if seksi == "Benda asli" else BENTUK
    nama = st.selectbox("Gambar", list(daftar), key=f"obj{n}{seksi}", label_visibility="collapsed")

    st.subheader("Gerakan")
    jenis = st.radio("Gerakan", ["Putar", "Cermin", "Perbesar/kecil", "Miringkan", "Geser", "Atur sendiri"],
                     key=f"jenis{n}", label_visibility="collapsed")

    def geser(label, lo, hi, awal, langkah_, kunci):
        return st.slider(label, lo, hi, awal, langkah_, key=f"sb_{kunci}{n}")

    def pusat():
        with st.expander("Titik pusat"):
            px = st.number_input("Pusat x", value=0.0, key=f"sb_px{n}")
            py = st.number_input("Pusat y", value=0.0, key=f"sb_py{n}")
        return px, py

    if jenis == "Putar":
        sudut = geser("Sudut putar (derajat)", -360, 360, 90, 15, "sd")
        px, py = pusat()
        op = ("Rotasi", [sudut, px, py], f"Putar {sudut}°")
    elif jenis == "Cermin":
        cermin = {"Sumbu Y": [-1,0,0,1], "Sumbu X": [1,0,0,-1], "Garis y = x": [0,1,1,0], "Titik (0,0)": [-1,0,0,-1]}
        sumbu = st.radio("Cermin terhadap", list(cermin), key=f"cm{n}")
        op = ("Refleksi", cermin[sumbu], f"Cermin {sumbu}")
    elif jenis == "Perbesar/kecil":
        k = geser("Ukuran (kali)", 0.0, 3.0, 1.5, 0.1, "k")
        px, py = pusat()
        op = ("Dilatasi", [k, px, py], f"Ukuran {k:g}x")
    elif jenis == "Miringkan":
        kx = geser("Miring mendatar", -2.0, 2.0, 1.0, 0.1, "kx")
        ky = geser("Miring tegak", -2.0, 2.0, 0.0, 0.1, "ky")
        op = ("Shear", [1, kx, ky, 1], f"Miring ({kx:g}, {ky:g})")
    elif jenis == "Geser":
        gx = geser("Geser kanan/kiri", -10.0, 10.0, 5.0, 0.5, "gx")
        gy = geser("Geser atas/bawah", -10.0, 10.0, 0.0, 0.5, "gy")
        op = ("Translasi", [gx, gy], f"Geser ({gx:g}, {gy:g})")
    else:
        k1, k2 = st.columns(2)
        a = k1.number_input("a", value=1.0, key=f"sb_a{n}")
        b = k2.number_input("b", value=2.0, key=f"sb_b{n}")
        c = k1.number_input("c", value=2.0, key=f"sb_c{n}")
        d = k2.number_input("d", value=4.0, key=f"sb_d{n}")
        op = ("Kustom", [a, b, c, d], "Atur sendiri")
    op = dict(zip(("jenis", "v", "label"), op))

    st.button("Mainkan animasi", type="primary", on_click=putar_ulang, use_container_width=True)
    st.button("Ulang dari awal", on_click=reset, use_container_width=True)
    with st.expander("Gabungkan beberapa gerakan"):
        st.button("Tambah gerakan ini", on_click=terap, args=(op,), use_container_width=True)
        k1, k2 = st.columns(2)
        k1.button("Undo", on_click=undo, disabled=not ss["riwayat"], use_container_width=True)
        k2.button("Redo", on_click=redo, disabled=not ss["redo"], use_container_width=True)
        for i, o in enumerate(ss["riwayat"], 1):
            st.write(f"{i}. {o['label']}")

# ========== HITUNG: tiap langkah dikalikan dari kiri ==========
langkah = ss["riwayat"] or [op]  # belum ada riwayat: tampilkan pratinjau
bagian = BENDA[nama] if nama in BENDA and seksi == "Benda asli" else mobil(nama) if nama in BODI else [(BENTUK[nama], "#d9734e")]
M = I3
frames = [I3]
for o in langkah:
    frames += [kali(matriks_langkah(o, i / 30), M) for i in range(1, 31)]
    M = kali(matriks_langkah(o), M)
M = [[round(x, 6) + 0 for x in b] for b in M]

awal_titik = max((p for p, _ in bagian), key=len) if nama in BENDA and seksi == "Benda asli" else bagian[0][0]
akhir_titik = terapkan(M, awal_titik)

# ========== ANIMASI (titik sudah dihitung di Python) ==========
HTML = """
<div style="font-family:sans-serif;color:#64748b">
<canvas id="c" width="900" height="640" style="width:100%;background:#111827;border-radius:14px"></canvas>
<div style="margin-top:8px"><button id="p">Play</button> <button id="s">Pause</button> <button id="u">Ulang</button>
<span style="margin-left:12px">Abu-abu: awal &nbsp; Berwarna: hasil</span></div></div>
<style>button{background:#2563eb;color:#fff;border:0;border-radius:8px;padding:8px 18px;cursor:pointer}</style>
<script>
const D=__DATA__, c=document.getElementById('c'), g=c.getContext('2d');
let f=Math.max(0,D.frames.length-31), jalan=false;
const W=c.width,H=c.height,u=Math.min(W/D.lebar,H/D.tinggi),X=x=>W/2+(x-D.cx)*u,Y=y=>H/2-(y-D.cy)*u;
function garis(a,b,w,col){g.strokeStyle=col;g.lineWidth=w;g.beginPath();g.moveTo(...a);g.lineTo(...b);g.stroke()}
function poli(p,isi,tepi){g.beginPath();p.forEach((q,i)=>i?g.lineTo(X(q[0]),Y(q[1])):g.moveTo(X(q[0]),Y(q[1])));g.closePath();
 if(isi){g.fillStyle=isi;g.fill()}g.strokeStyle=tepi;g.lineWidth=1.5;g.stroke()}
function tanda(p,t,col){g.fillStyle=col;g.beginPath();g.arc(X(p[0]),Y(p[1]),5,0,7);g.fill();g.fillText(t+' ('+p[0].toFixed(1)+', '+p[1].toFixed(1)+')',X(p[0])-40,Y(p[1])-(t=='awal'?100:80))}
function gambar(){
 g.clearRect(0,0,W,H);g.font='14px sans-serif';
 const s=Math.max(1,Math.ceil(Math.max(D.lebar,D.tinggi)/20));
 const x0=Math.floor((D.cx-W/2/u)/s)*s,x1=D.cx+W/2/u,y0=Math.floor((D.cy-H/2/u)/s)*s,y1=D.cy+H/2/u;
 for(let i=x0;i<=x1;i+=s){garis([X(i),0],[X(i),H],1,'#1f2a3d');if(i){g.fillStyle='#64748b';g.fillText(i,X(i)-4,Y(0)+16)}}
 for(let i=y0;i<=y1;i+=s){garis([0,Y(i)],[W,Y(i)],1,'#1f2a3d');if(i){g.fillStyle='#64748b';g.fillText(i,X(0)+6,Y(i)+4)}}
 garis([0,Y(0)],[W,Y(0)],3,'#94a3b8');garis([X(0),0],[X(0),H],2,'#64748b');
 D.awal.forEach(p=>poli(p,'rgba(148,163,184,.18)','#64748b'));
 D.frames[f].forEach((p,i)=>poli(p,D.warna[i],'#e2e8f0'));
 tanda(D.pa,'awal','#94a3b8');tanda(D.pusat[f],'posisi','#fbbf24');tanda([0,0],'O','#f87171');
}
function putar(){if(!jalan)return;if(f<D.frames.length-1){f++;gambar();setTimeout(putar,33)}else jalan=false}
document.getElementById('p').onclick=()=>{if(jalan)return;if(f>=D.frames.length-1)f=0;jalan=true;putar()};
document.getElementById('s').onclick=()=>{jalan=false};
document.getElementById('u').onclick=()=>{jalan=false;f=0;gambar()};
gambar();jalan=true;putar();
</script>
"""

semua = [[terapkan(F, p) for p, _ in bagian] for F in frames]
tengah = (sum(p[0] for p in awal_titik) / len(awal_titik), sum(p[1] for p in awal_titik) / len(awal_titik))
pusat_frame = [terapkan(F, [tengah])[0] for F in frames]
xs = [q[0] for fr in semua for p in fr for q in p] + [q[0] for p, _ in bagian for q in p] + [0]
ys = [q[1] for fr in semua for p in fr for q in p] + [q[1] for p, _ in bagian for q in p] + [0]
data = {"frames": semua, "awal": [p for p, _ in bagian], "warna": [w for _, w in bagian],
        "lebar": max(max(xs) - min(xs) + 2, 12), "tinggi": max(max(ys) - min(ys) + 4, 7),
        "cx": (max(xs) + min(xs)) / 2, "cy": (max(ys) + min(ys)) / 2, "main": ss.get("main", 0), "pa": pusat_frame[0], "pusat": pusat_frame}

def m3(X):
    return r"\begin{bmatrix}" + r"\\".join("&".join(f"{v:.3g}" for v in b) for b in X) + r"\end{bmatrix}"

tengah_kol, kanan = st.columns([2.4, 1], gap="medium")
st.title("Simulator Transformasi 2D")
st.caption("Atur gambar dan gerakan di panel samping.")
halaman = HTML.replace("__DATA__", json.dumps(data))
if hasattr(st, "iframe"):
    st.iframe(halaman, height=720)
else:  # Streamlit versi lama
    components.html(halaman, height=720)
if ss["riwayat"]:
    st.caption("Menampilkan gabungan gerakan. Klik Ulang dari awal untuk mencoba satu gerakan lagi.")

with st.expander("Lihat matriks dan koordinat"):
    for i, o in enumerate(langkah, 1):
        st.write(f"**{i}. {o['label']}**")
        st.latex(f"M_{i} = " + m3(matriks_langkah(o)))
    urut = " · ".join(f"M_{i}" for i in range(len(langkah), 0, -1))
    st.latex(f"M = {urut} = " + m3(M))
    x, y = awal_titik[0]
    st.latex("M" + m3([[x], [y], [1]]) + "=" + m3(kali(M, [[x], [y], [1]])))
    st.code("\n".join(f"({p[0]:g}, {p[1]:g})  →  ({q[0]:g}, {q[1]:g})" for p, q in zip(awal_titik, akhir_titik)))

# ========== PERHITUNGAN LANJUTAN (fitur lama) ==========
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

P = [[p[0] for p in awal_titik], [p[1] for p in awal_titik]]
H = [[p[0] for p in akhir_titik], [p[1] for p in akhir_titik]]
A = [[M[0][0], M[0][1]], [M[1][0], M[1][1]]]  # bagian linier 2x2 dari M
det = det2(A)
st.divider()
st.subheader("Perhitungan aljabar matriks")
st.latex(rf"A = \begin{{bmatrix}} {A[0][0]:.3g} & {A[0][1]:.3g} \\ {A[1][0]:.3g} & {A[1][1]:.3g} \end{{bmatrix}}, \quad \det(A) = {det:.3g}")
tab2, tab3, tab4, tab5 = st.tabs(["Dasar Matriks", "OBE & SPL", "Ruang Vektor", "Eigen"])

# ========== TAHAP 4: DASAR MATRIKS ==========
with tab2:
    st.write(f"P (koordinat) berordo 2 x {len(P[0])}. Elemen baris 1 kolom 1 = {P[0][0]:g}")
    st.code("P =\n" + teks(P))
    st.code("A x P (bagian linier) =\n" + teks(kali(A, P)))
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