"""Пневмокуб: струйный (пневмонический) калькулятор, печатается одной деталью без сборки.

Входы: воздух на порт A_i (число), B_j (число), OP_k (операция + − × ÷). Выход: свист
ячейки (i, j, k) на частоте её результата. Физика и таблицы — physics_pneumo.py.

Строение (ось Z = направление печати), каждый слой k = одна операция, снизу вверх:
  плита-ресивер OP_k (вся площадь слоя, на столбиках) -> раздаточные каналы A_i (вдоль Y)
  -> каналы B_j (вдоль X, этажом выше) -> камера соударения с тремя стойками-соплами
  (A дует по +X, B по +Y, OP снизу по +Z, встреча в центре) -> перегородка с горлом свистка
  на диагонали (1,1,1) -> камера свистка Гельмгольца (объём = частота результата).
Каждая камера соударения открыта в вентиляционные колодцы по углам (сквозные на всю высоту):
через них уходит воздух «неправильных» струй и выходит звук.
Снаружи: стояки A_i вдоль края -Y, стояки B_j вдоль края -X, стояки OP_k между стояками A;
на крышке штуцеры под шланг с дросселем в основании (выравнивает давление в каналах при
общем регуляторе ~1 бар).

python make_pneumo_cube.py            -> полный куб 10×10×4 (400 ячеек)
python make_pneumo_cube.py --n 3      -> мини-куб 3×3×4 (числа 0..2)
python make_pneumo_cube.py --n 1 --layers 1   -> одна тестовая ячейка с тремя портами
"""
import argparse
import math
import os
from functools import reduce

import manifold3d as mf
import numpy as np
import trimesh

import physics_pneumo as PH

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = r"C:\Users\semin\OneDrive\Рабочий стол\3D печать\в очереди\пневмокуб"

# ---------------- ячейка ----------------
P = 18.0                     # шаг ячеек, мм
T = 1.6                      # стенка
VS = 2.5                     # вентиляционный колодец, сторона
SLV = VS / 2 + T             # полуширина обечайки колодца (2.85)
NOZ = PH.NOZ                 # сопло 0.8×0.8
PIL = 1.2                    # полуразмер стойки сопла (2.4×2.4)
G = 2.4                      # от среза сопла до точки встречи
H_JET = 4.5                  # подъём слитой струи от точки встречи до перегородки с горлом
CX = CY = P / 2              # точка встречи в плане — центр ячейки
RIS = CX - G - PIL           # 5.4: ось стойки A по X (стойки B — по Y)
TUBE_X0, TUBE_X1 = 3.1, 7.2  # раздаточный канал (в координатах ячейки), 4.1 × 5.5 мм
CAV_HI = 15.0                # камера свистка занимает [CAV_HI-a, CAV_HI]² в плане
MOUTH_AT = CX + H_JET        # 13.5: куда приходит струя (1,1,1) на перегородке
MOUTH_BACK = 0.35            # горло сдвинуто к центру на 0.35·s: струя бьёт в дальнюю кромку
VENT = 2.6                   # угловой вырез камеры к колодцу
PLEN_PIL = 2.5               # столбики в плите-ресивере (держат её потолок)

# ---------------- этажи внутри слоя ----------------
Z_PLEN0, PLEN_H = T, 5.0
Z_A0, TUBE_H = Z_PLEN0 + PLEN_H + T, 5.5
Z_B0 = Z_A0 + TUBE_H + 1.2
Z_FLOOR0 = Z_B0 + TUBE_H
Z_CH0 = Z_FLOOR0 + T
ZC = Z_CH0 + 4.5                     # точка встречи струй
Z_CEIL = ZC + H_JET                  # перегородка с горлом
Z_CAV0 = Z_CEIL + PH.T_ROOF          # дно камеры свистка

# ---------------- поля, стояки, крышка ----------------
TRUNK_W = 7.0
TR_Y0, TR_Y1 = -12.0, -5.0           # стояки A (по Y); стояки B зеркально по X
OP_Y0 = -20.0                        # стояки OP: глубже в поле -Y
OP_X0, OP_X1 = 10.25, 18.05          # стояк OP_k по X относительно x_k (между стояками A_k и A_k+1)
TAB_Y0 = -6.0
CAP = 3.0
BARB_H, BARB_R, BARB_BORE = 14.0, 4.75, 2.75   # штуцер под шланг 8 мм внутр.
ORIF_MIN = 1.5                                 # дроссель не уже 1.5 мм (мелкие кубы — дуть ртом)
SEG = 48


def box(x0, x1, y0, y1, z0, z1):
    return mf.Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])


def cyl(x, y, z0, z1, r, r2=None):
    return mf.Manifold.cylinder(z1 - z0, r, r if r2 is None else r2, SEG).translate([x, y, z0])


def union(ms):
    ms = [m for m in ms if m is not None]
    if not ms:
        return mf.Manifold()
    return mf.Manifold.batch_boolean(ms, mf.OpType.Add) if len(ms) > 1 else ms[0]


def text_solid(s, size, h):
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    tp = TextPath((0, 0), s, size=size, prop=FontProperties(family="DejaVu Sans", weight="bold"))
    polys = [np.asarray(p, dtype=np.float64) for p in tp.to_polygons() if len(p) > 2]
    if not polys:
        return None
    return mf.CrossSection(polys, mf.FillRule.EvenOdd).extrude(h)


class Cube:
    def __init__(self, n, layers, test_rank=None):
        self.n, self.L = n, layers
        self.ops = PH.OPS[:layers]
        self.vals = PH.value_list(n, self.ops)
        self.rank = {v: r for r, v in enumerate(self.vals)}
        self.nt = len(self.vals)
        self.test_rank = test_rank
        hmax = max(PH.whistle(r, self.nt)["h"] for r in range(self.nt))
        self.layer_h = Z_CAV0 + math.ceil(hmax) + 0.0
        self.z_cap = layers * self.layer_h
        self.z_top = self.z_cap + CAP
        gx = n * P
        self.x0 = TR_Y0 - T                                   # стояки B занимают x∈[-12,-5]
        self.x1 = max(gx + SLV, (layers - 1) * P + OP_X1 + T)
        self.y0 = OP_Y0 - T
        self.y1 = gx + SLV
        self.budget = PH.budget(n, layers)

    # --- одна ячейка (i, j) слоя k; все координаты абсолютные ---
    def cell(self, i, j, k, voids, solids, bores):
        x, y, z = i * P, j * P, k * self.layer_h
        val = PH.result(i, j, self.ops[k])
        r = self.rank[val] if self.test_rank is None else self.test_rank
        w = PH.whistle(r, self.nt)
        # камера соударения и угловые вырезы к колодцам
        voids.append(box(x + T, x + P - T, y + T, y + P - T, z + Z_CH0, z + Z_CEIL))
        for cx_, cy_ in ((0, 0), (P, 0), (0, P), (P, P)):
            sx, sy = (1 if cx_ == 0 else -1), (1 if cy_ == 0 else -1)
            bores.append(box(*sorted((x + cx_ + sx * 1.0, x + cx_ + sx * VENT)),      # режется после обечаек
                             *sorted((y + cy_ + sy * 1.0, y + cy_ + sy * VENT)),
                             z + Z_CH0, z + Z_CEIL))
        # камера свистка
        a, h = w["a"], w["h"]
        voids.append(box(x + CAV_HI - a, x + CAV_HI, y + CAV_HI - a, y + CAV_HI,
                         z + Z_CAV0, z + Z_CAV0 + h))
        # стойки сопел: A (дует по +X), B (по +Y), OP (снизу, по +Z)
        solids.append(box(x + RIS - PIL, x + RIS + PIL, y + CY - PIL, y + CY + PIL, z + Z_CH0 - 0.1, z + ZC + PIL))
        solids.append(box(x + CX - PIL, x + CX + PIL, y + RIS - PIL, y + RIS + PIL, z + Z_CH0 - 0.1, z + ZC + PIL))
        solids.append(box(x + CX - PIL, x + CX + PIL, y + CY - PIL, y + CY + PIL, z + Z_CH0 - 0.1, z + ZC - G))
        # столбики под потолок плиты-ресивера
        for px, py in ((4.5, 13.5), (13.5, 4.5)):
            solids.append(box(x + px - PLEN_PIL / 2, x + px + PLEN_PIL / 2, y + py - PLEN_PIL / 2,
                              y + py + PLEN_PIL / 2, z + Z_PLEN0 - 0.1, z + Z_PLEN0 + PLEN_H + 0.1))
        # каналы сопел: подъём из раздаточного канала + выход через стенку стойки
        hn = NOZ / 2
        bores.append(box(x + RIS - hn, x + RIS + hn, y + CY - hn, y + CY + hn, z + Z_A0 + 1.0, z + ZC + hn))
        bores.append(box(x + RIS - hn, x + RIS + PIL + 0.3, y + CY - hn, y + CY + hn, z + ZC - hn, z + ZC + hn))
        bores.append(box(x + CX - hn, x + CX + hn, y + RIS - hn, y + RIS + hn, z + Z_B0 + 1.0, z + ZC + hn))
        bores.append(box(x + CX - hn, x + CX + hn, y + RIS - hn, y + RIS + PIL + 0.3, z + ZC - hn, z + ZC + hn))
        bores.append(box(x + CX - hn, x + CX + hn, y + CY - hn, y + CY + hn, z + Z_PLEN0 + 1.0, z + ZC - G + 0.3))
        # горло свистка в перегородке
        s = w["mouth"]
        mx = x + MOUTH_AT - MOUTH_BACK * s
        my = y + MOUTH_AT - MOUTH_BACK * s
        bores.append(box(mx - s / 2, mx + s / 2, my - s / 2, my + s / 2, z + Z_CEIL - 0.1, z + Z_CAV0 + 0.1))
        return val, r, w

OPS_LABEL = {"+": "+", "-": "−", "*": "×", "/": "÷"}
BARB_R_OP = 4.75                      # OP-порт под шланг 8 мм (через него идёт в 2.5 раза больше воздуха)


def barb(x, y, z0, r, ridge_z):
    parts = [cyl(x, y, z0, z0 + BARB_H, r)]
    for dz in ridge_z:
        parts.append(cyl(x, y, z0 + dz, z0 + dz + 2.5, r + 0.55, r))
    return union(parts)


class Build(Cube):
    def ports(self):
        """(x, y, подпись, тип, радиус штуцера, высоты ёлочек)"""
        out = []
        for i in range(self.n):
            c = i * P + (TUBE_X0 + TUBE_X1) / 2
            out.append((c, (TR_Y0 + TR_Y1) / 2, f"A{i}", "A", BARB_R, (3.0, 8.0)))
            out.append(((TR_Y0 + TR_Y1) / 2, c, f"B{i}", "B", BARB_R, (3.0, 8.0)))
        for k in range(self.L):
            out.append((k * P + (OP_X0 + OP_X1) / 2, (OP_Y0 + TR_Y1) / 2, OPS_LABEL[self.ops[k]], "OP",
                        BARB_R_OP, (5.5, 10.5)))
        return out

    def build(self):
        n, L, gx = self.n, self.L, self.n * P
        voids, solids, bores, shafts, sleeves = [], [], [], [], []
        self.cells = []
        tr_mid = (TR_Y0 + TR_Y1) / 2
        for k in range(L):
            z, xk = k * self.layer_h, k * P
            voids.append(box(T, gx - T, T, gx - T, z + Z_PLEN0, z + Z_PLEN0 + PLEN_H))          # плита OP_k
            voids.append(box(xk + OP_X0, xk + OP_X1, TAB_Y0, T + 0.1, z + Z_PLEN0, z + Z_PLEN0 + PLEN_H))
            for i in range(n):
                xi = i * P
                voids.append(box(xi + TUBE_X0, xi + TUBE_X1, tr_mid, gx - T, z + Z_A0, z + Z_A0 + TUBE_H))
                voids.append(box(tr_mid, gx - T, xi + TUBE_X0, xi + TUBE_X1, z + Z_B0, z + Z_B0 + TUBE_H))
                for j in range(n):
                    self.cells.append((i, j, k) + self.cell(i, j, k, voids, solids, bores))
        for i in range(n):                                                                    # стояки A_i, B_i
            c = i * P + (TUBE_X0 + TUBE_X1) / 2
            voids.append(box(c - TRUNK_W / 2, c + TRUNK_W / 2, TR_Y0, TR_Y1, Z_A0, self.z_cap))
            voids.append(box(TR_Y0, TR_Y1, c - TRUNK_W / 2, c + TRUNK_W / 2, Z_B0, self.z_cap))
        for k in range(L):                                                                    # стояки OP_k
            xk = k * P
            voids.append(box(xk + OP_X0, xk + OP_X1, OP_Y0, TR_Y1, k * self.layer_h + Z_PLEN0, self.z_cap))
        for i in range(1, n + 1):                                                             # колодцы
            for j in range(1, n + 1):
                x, y = i * P, j * P
                shafts.append(box(x - VS / 2, x + VS / 2, y - VS / 2, y + VS / 2, -0.1, self.z_top + 0.1))
                sleeves.append(box(x - SLV, x + SLV, y - SLV, y + SLV, 0, self.z_top))
        barbs, pbores, labels = [], [], []
        for (px, py, lab, kind, r, ridges) in self.ports():
            barbs.append(barb(px, py, self.z_top, r, ridges))
            d = max(ORIF_MIN, self.budget[kind]["orifice_d_mm"])
            pbores.append(cyl(px, py, self.z_cap - 0.1, self.z_top + 0.6, d / 2))             # дроссель в крышке
            pbores.append(cyl(px, py, self.z_top + 0.6, self.z_top + BARB_H + 0.1, BARB_BORE))
            txt = text_solid(lab, 3.2, 0.6)
            if txt is not None:
                if kind == "A":
                    txt = txt.translate([px - 2.6, -3.8, self.z_top])
                elif kind == "B":
                    txt = txt.translate([-3.8, py - 1.4, self.z_top])
                else:
                    txt = txt.translate([px - 1.5, OP_Y0 - 1.0, self.z_top])
                labels.append(txt)
        outer = box(self.x0, self.x1, self.y0, self.y1, 0, self.z_top)
        body = outer - union(voids)
        body = body + union(solids + sleeves)
        body = body - union(shafts + bores)
        body = body + union(barbs)
        body = body - union(pbores)
        body = body + union(labels)
        self.body = body
        return body


def tm(man):
    msh = man.to_mesh()
    return trimesh.Trimesh(np.asarray(msh.vert_properties)[:, :3], np.asarray(msh.tri_verts), process=False)


def drawing(mesh, cube, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    span = min(cube.n, 2) * P
    panels = [
        ("сечение по диагонали ячейки (0,0): стойка OP, точка встречи, горло, камера свистка",
         (CX, CY, 0), (1, -1, 0), None),
        (f"план на высоте струй z={ZC:.1f} (камеры, три стойки-сопла, вырезы к колодцам)",
         (0, 0, ZC), (0, 0, 1), (-22, span + 4, -22, span + 4)),
        (f"план каналов A z={Z_A0 + 2:.1f}", (0, 0, Z_A0 + 2), (0, 0, 1), (-22, span + 4, -22, span + 4)),
        (f"план плиты-ресивера z={Z_PLEN0 + 2:.1f}", (0, 0, Z_PLEN0 + 2), (0, 0, 1), (-22, span + 4, -22, span + 4)),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(16, 16))
    for ax, (title, org, nrm, lim) in zip(axes.ravel(), panels):
        sec = mesh.section(plane_origin=org, plane_normal=nrm)
        if sec is not None:
            nrm = np.asarray(nrm, float) / np.linalg.norm(nrm)
            e2 = np.array([0, 0, 1.0]) if abs(nrm[2]) < 0.9 else np.array([0, 1.0, 0])
            e1 = np.cross(e2, nrm)
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(nrm, e1)
            v = np.asarray(sec.vertices)
            uv = np.c_[v @ e1, v @ e2]
            for e in sec.entities:
                pts = uv[e.points]
                ax.plot(pts[:, 0], pts[:, 1], "k-", lw=0.7)
            ax.set_xlabel("вдоль плоскости, мм" if abs(nrm[2]) < 0.9 else "x, мм")
            ax.set_ylabel("z, мм" if abs(nrm[2]) < 0.9 else "y, мм")
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=10)
        if lim and abs(nrm[2]) > 0.9:
            ax.set_xlim(lim[0], lim[1])
            ax.set_ylim(lim[2], lim[3])
        ax.grid(True, lw=0.3)
    fig.suptitle(f"Пневмокуб {cube.n}×{cube.n}×{cube.L}: {cube.x1 - cube.x0:.0f}×{cube.y1 - cube.y0:.0f}×"
                 f"{cube.z_top:.0f} мм, слой {cube.layer_h:.1f} мм", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=PH.N_FULL)
    ap.add_argument("--layers", type=int, default=len(PH.OPS))
    ap.add_argument("--name", default=None)
    ap.add_argument("--test-rank", type=int, default=None, help="всем ячейкам один ранг свистка (тест)")
    ap.add_argument("--no-draw", action="store_true")
    a = ap.parse_args()
    name = a.name or (f"pneumo_cell_test" if a.n == 1 and a.layers == 1 else f"pneumo_cube_{a.n}x{a.n}x{a.layers}")
    os.makedirs(OUT, exist_ok=True)
    cube = Build(a.n, a.layers, a.test_rank)
    print(f"{name}: габарит {cube.x1 - cube.x0:.1f} × {cube.y1 - cube.y0:.1f} × {cube.z_top + BARB_H:.1f} мм "
          f"(слой {cube.layer_h:.1f}), ячеек {a.n * a.n * a.layers}, тонов {cube.nt}")
    body = cube.build()
    mesh = tm(body)
    vol = mesh.volume / 1000.0
    print(f"треугольников {len(mesh.faces)}, водонепроницаемость {mesh.is_watertight}, "
          f"пластик {vol:.0f} см³ ≈ {vol * 1.24:.0f} г PLA (сплошная печать)")
    stl = os.path.join(OUT, name + ".stl")
    mesh.export(stl)
    print("STL:", stl)
    with open(os.path.join(OUT, name + "_таблица.txt"), "w", encoding="utf-8") as f:
        f.write(f"Пневмокуб {a.n}×{a.n}×{a.layers}. Частоты расчётные (±10–15 %), после печати откалибровать.\n")
        f.write("ранг  результат  частота,Гц  горло,мм  камера a×h,мм  ячеек\n")
        for r, v in enumerate(cube.vals):
            w = PH.whistle(r, cube.nt)
            cnt = sum(1 for c in cube.cells if c[3] == v)
            f.write(f"{r:4d}  {str(v):>9}  {w['f']:10.0f}  {w['mouth']:8.2f}  {w['a']:5.1f}×{w['h']:5.1f}  {cnt:5d}\n")
        b = cube.budget
        f.write(f"\nРасход при {PH.P_PLENUM:.0f} Па в каналах: A {b['A']['q_lmin']:.0f}, B {b['B']['q_lmin']:.0f}, "
                f"OP {b['OP']['q_lmin']:.0f} л/мин; всего {b['total_lmin']:.0f} л/мин.\n")
        f.write(f"Дроссели в крышке (шланг {PH.P_HOSE / 1e3:.0f} кПа): A/B Ø{max(ORIF_MIN, b['A']['orifice_d_mm']):.1f}, "
                f"OP Ø{max(ORIF_MIN, b['OP']['orifice_d_mm']):.1f} мм.\n")
    if not a.no_draw:
        drawing(mesh, cube, os.path.join(HERE, f"drawing_{a.n}x{a.n}x{a.layers}.png"))
        print("чертёж: drawing_*.png")


if __name__ == "__main__":
    main()
