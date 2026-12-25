"""Пневмокуб — физика: таблица результатов, частоты свистков, объёмы камер, расходы воздуха.

Логика куба — пассивная струйная (пневмоника без подвижных частей, как в советских
струйных элементах «Волга»: пассивный элемент И на соударении струй). Ячейка (i, j, k)
получает три сопла: от числа A_i, числа B_j и операции OP_k. Три равные струи встречаются
под прямыми углами друг к другу; только когда дуют ВСЕ ТРИ, суммарная струя идёт по
диагонали (1,1,1) и задевает горло свистка Гельмгольца. Одна или две струи улетают в
вентиляционные колодцы под углом >=35° от горла и свисток молчит.

У каждой ячейки СВОЙ свисток, настроенный на частоту её результата: так не нужно сводить
400 выходов к 40 свисткам (без подвижных частей обратные утечки через соседние ячейки
не остановить). Одинаковые результаты = одинаковые свистки = одна частота.

Частота свистка Гельмгольца: f = c/(2π)·sqrt(S/(V·L')), L' = t + 1.7·sqrt(S/π)
(t — толщина перегородки с горлом). Формула даёт ±10–15 %, поэтому таблицу
частота->число после печати один раз калибруют (см. README).
"""
import math

# ---------------- что считаем ----------------
N_FULL = 10                       # числа 0..9
OPS = ["+", "-", "*", "/"]        # слой k = операция
ERR = "ERR"                       # отрицательное, деление на 0, нецелое частное

# ---------------- воздух ----------------
RHO, C_SOUND, NU = 1.2, 343.0, 1.5e-5
P_PLENUM = 3000.0                 # Па: давление в раздаточных каналах (цель)
P_HOSE = 100e3                    # Па изб.: регулятор компрессора (~1 бар)
NOZ = 0.8                         # мм: сторона квадратного сопла
CD_NOZ, CD_ORIF = 0.65, 0.80      # коэффициенты расхода: сопло, дроссель порта
GAMMA, R_AIR, T_AIR = 1.4, 287.0, 293.0

# ---------------- свистки ----------------
F_LO = 950.0                      # Гц: самая низкая частота (ранг 0 = ERR)
MAX_STEP_ST = 2.0                 # полутонов: шаг между соседними тонами, не больше
SPAN_ST = 30.0                    # полутонов: вся шкала при 41 тоне (шаг 0.75 полутона)
T_ROOF = 1.6                      # мм: перегородка камера/свисток (в ней горло)
MOUTH_MIN, MOUTH_MAX = 1.5, 3.0   # мм: сторона квадратного горла (малое V — большое горло)
CAV_SIDE_MAX = 12.0               # мм: максимальная сторона камеры свистка
CAV_H_MIN = 5.0                   # мм: минимальная высота камеры свистка


def result(i, j, op):
    if op == "+":
        return i + j
    if op == "-":
        return i - j if i >= j else ERR
    if op == "*":
        return i * j
    if op == "/":
        return i // j if j and i % j == 0 else ERR
    raise ValueError(op)


def value_list(n, ops=OPS):
    vals = {result(i, j, op) for i in range(n) for j in range(n) for op in ops}
    nums = sorted(v for v in vals if v != ERR)
    return ([ERR] if ERR in vals else []) + nums      # ранг 0 = ERR (самый низкий тон)


def rank_of(n, ops=OPS):
    return {v: r for r, v in enumerate(value_list(n, ops))}


def step_semitones(n_tones):
    return min(MAX_STEP_ST, SPAN_ST / max(1, n_tones - 1))


def freq(rank, n_tones):
    return F_LO * 2 ** (rank * step_semitones(n_tones) / 12.0)


def mouth_side(rank, n_tones):
    t = rank / max(1, n_tones - 1)
    return MOUTH_MIN + (MOUTH_MAX - MOUTH_MIN) * t


def cavity_volume_mm3(f, s):
    """Объём камеры Гельмгольца под частоту f при квадратном горле стороной s (мм)."""
    S = (s * 1e-3) ** 2
    L = T_ROOF * 1e-3 + 1.7 * math.sqrt(S / math.pi)
    V = S / (L * (2 * math.pi * f / C_SOUND) ** 2)
    return V * 1e9


def cavity_dims(v_mm3):
    """Сторона a и высота h камеры свистка (квадратный столбик a×a×h)."""
    if v_mm3 / CAV_SIDE_MAX ** 2 >= CAV_H_MIN:
        a = CAV_SIDE_MAX
    else:
        a = math.sqrt(v_mm3 / CAV_H_MIN)
    return a, v_mm3 / a ** 2


def whistle(rank, n_tones):
    f = freq(rank, n_tones)
    s = mouth_side(rank, n_tones)
    v = cavity_volume_mm3(f, s)
    a, h = cavity_dims(v)
    return {"f": f, "mouth": s, "V": v, "a": a, "h": h}


def nozzle_flow(p=P_PLENUM, noz=NOZ):
    """м³/с через одно сопло (несжимаемо, p << 1 бар)."""
    v = math.sqrt(2 * p / RHO)
    return CD_NOZ * (noz * 1e-3) ** 2 * v, v


def orifice_area(q, p_hose=P_HOSE):
    """Площадь дросселя порта (м²), пропускающего q м³/с (при плотности окружающего воздуха)
    из шланга с избыточным давлением p_hose в раздаточный канал (~атмосфера)."""
    p0, pa = p_hose + 101325.0, 101325.0
    m = q * RHO
    if pa / p0 <= (2 / (GAMMA + 1)) ** (GAMMA / (GAMMA - 1)):          # критическое истечение
        k = math.sqrt(GAMMA / (R_AIR * T_AIR)) * (2 / (GAMMA + 1)) ** ((GAMMA + 1) / (2 * (GAMMA - 1)))
        return m / (CD_ORIF * p0 * k)
    rho_up = p0 / (R_AIR * T_AIR)
    return m / (CD_ORIF * math.sqrt(2 * p_hose * rho_up))


def budget(n, layers=len(OPS), p=P_PLENUM):
    q1, v = nozzle_flow(p)
    fan = {"A": n * layers, "B": n * layers, "OP": n * n}
    out = {"v_jet": v, "Re": v * NOZ * 1e-3 / NU, "q_nozzle_lmin": q1 * 6e4}
    for key, f in fan.items():
        q = q1 * f
        out[key] = {"fanout": f, "q_lmin": q * 6e4,
                    "orifice_d_mm": 2 * math.sqrt(orifice_area(q) / math.pi) * 1e3}
    out["total_lmin"] = (fan["A"] + fan["B"] + fan["OP"]) * q1 * 6e4
    return out


def table(n, ops=OPS):
    vals = value_list(n, ops)
    nt = len(vals)
    rows = []
    for r, v in enumerate(vals):
        w = whistle(r, nt)
        cells = sum(1 for i in range(n) for j in range(n) for op in ops if result(i, j, op) == v)
        rows.append((r, v, cells, w))
    return rows


if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else N_FULL
    rows = table(n)
    print(f"N={n}: тонов {len(rows)}, шаг {step_semitones(len(rows)):.2f} полутона")
    print(" ранг  результат  ячеек    f,Гц  горло,мм   V,мм³  камера a×h, мм")
    for r, v, c, w in rows:
        print(f"{r:5d} {str(v):>10} {c:6d} {w['f']:8.0f} {w['mouth']:8.2f} {w['V']:8.0f}  {w['a']:5.1f}×{w['h']:5.1f}")
    b = budget(n)
    print(f"\nструя {b['v_jet']:.0f} м/с, Re {b['Re']:.0f}, сопло {b['q_nozzle_lmin']:.2f} л/мин при {P_PLENUM:.0f} Па")
    for k in ("A", "B", "OP"):
        d = b[k]
        print(f"  порт {k}: {d['fanout']} сопел, {d['q_lmin']:.0f} л/мин, дроссель Ø{d['orifice_d_mm']:.1f} мм при {P_HOSE/1e3:.0f} кПа в шланге")
    print(f"  всего при работе: {b['total_lmin']:.0f} л/мин свободного воздуха")
