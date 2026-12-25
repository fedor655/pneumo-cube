"""Проверка: ключевые точки воздушного пути ячейки (0,0,0) должны быть ПУСТЫМИ, стенки — ТВЕРДЫМИ."""
import sys, numpy as np, trimesh
import make_pneumo_cube as M
stl = sys.argv[1]
mesh = trimesh.load(stl)
c = M.Build(int(sys.argv[2]), int(sys.argv[3]))
tr = (M.TR_Y0 + M.TR_Y1) / 2
void = {
 "стояк A0": (5.15, tr, M.Z_A0 + 5), "канал A0 у стояка": (5.15, -3, M.Z_A0 + 2), "канал A0 под ячейкой": (5.15, 9, M.Z_A0 + 2),
 "подъём A": (M.RIS, M.CY, M.Z_B0 + 2), "срез сопла A": (M.RIS + M.PIL + 0.2, M.CY, M.ZC),
 "стояк B0": (tr, 5.15, M.Z_B0 + 5), "канал B0": (9, 5.15, M.Z_B0 + 2), "срез сопла B": (M.CX, M.RIS + M.PIL + 0.2, M.ZC),
 "стояк OP": (14.15, -12, M.Z_PLEN0 + 2), "язык OP": (14.15, -2, M.Z_PLEN0 + 2), "плита OP": (9, 4, M.Z_PLEN0 + 2),
 "подъём OP": (M.CX, M.CY, M.Z_A0 + 2), "срез сопла OP": (M.CX, M.CY, M.ZC - M.G + 0.1),
 "точка встречи": (M.CX, M.CY, M.ZC), "горло": (M.MOUTH_AT - 0.5, M.MOUTH_AT - 0.5, M.Z_CEIL + 0.8),
 "камера свистка": (13, 13, M.Z_CAV0 + 2), "угловой вырез": (M.P - 1.8, M.P - 1.8, M.ZC), "колодец": (M.P, M.P, M.ZC),
 "дроссель A0": (5.15, tr, c.z_cap + 1.5), "штуцер A0": (5.15, tr, c.z_top + 5),
}
solid = {
 "стенка A/B каналов": (5.15, 5.15, M.Z_A0 + M.TUBE_H + 0.6), "пол камеры": (12, 12, M.Z_FLOOR0 + 0.8),
 "перегородка у горла": (M.MOUTH_AT - 3, M.MOUTH_AT + 1, M.Z_CEIL + 0.8), "крыша камеры свистка": (12, 12, c.layer_h + 0.8),
 "стойка A (тело)": (M.RIS - 0.9, M.CY + 0.9, M.ZC - 0.9), "обечайка колодца": (M.P - 2.3, M.P, M.Z_CAV0 + 3),
 "стенка между плитой и колодцем": (M.P - 2.3, M.P, M.Z_PLEN0 + 2), "крышка": (9, 9, c.z_cap + 1.5),
}
inside = mesh.contains(np.array(list(void.values()) + list(solid.values())))
bad = 0
for (name, p), ins in zip(list(void.items()) + list(solid.items()), inside):
    want = name in solid
    ok = ins == want
    bad += not ok
    print(("ok  " if ok else "BAD ") + f"{name:34s} {p} -> {'тело' if ins else 'пусто'}")
print("ошибок:", bad)
