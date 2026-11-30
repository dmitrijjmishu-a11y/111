# -*- coding: utf-8 -*-
"""
Точки касания цилиндра для КИМ — 2D/3D-предпросмотр.

Параметры: тип (наружный/внутренний), номер цилиндра, центр одного из
торцев (X, Y, Z), ось (i, j, k), диаметр, длина, точек на уровень,
количество уровней, угол первой точки, сектор в градусах, направление
обхода, переход (линейный/по дуге), отступ щупа, диаметр щупа, шаг сетки.

Уровни вдоль оси распределяются равномерно от торцев без смещения:
первый уровень — на заданном торце, последний — на противоположном;
при одном уровне — на заданном торце.

Возможности: ручное удаление точек (таблицей или кликом по графику),
возврат удалённых точек кликом по крестику на графике, предпросмотр
траектории (2D-развёртка и 3D-сцена), зум колесом мыши, проверка
столкновения щупа с деталью (зазор < 0.5 мм), экспорт CSV / TXT (DMIS) / DXF.

В DMIS координаты торца выводятся точно как введены (без пересчёта
в середину оси), точки измерения — строками PTMEAS/CART.
"""

import csv
import math

import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from tkinter import font as tkfont

import matplotlib
matplotlib.use('TkAgg')
from matplotlib import ticker
import mpl_toolkits.mplot3d  # noqa: F401 (3D-предпросмотр; важно для сборки EXE)
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

FONT_MAIN = ('Segoe UI', 10)
FONT_BOLD = ('Segoe UI', 10, 'bold')
FONT_MONO = ('Consolas', 9)

CLR_POINT = '#1f77b4'
CLR_DEL = '#d62728'
CLR_TRAJ = '#1f77b4'
CLR_FREE = '#ff7f0e'
CLR_NORM = '#d62728'
CLR_CIRC = '#5bb8d4'
CLR_CONN = '#8c8c8c'
CLR_HIT = '#c0392b'
CLR_ARC = '#2ca02c'

GAP_MIN = 0.5


def default_grid_step(diameter):
    """Шаг сетки по умолчанию в зависимости от диаметра цилиндра."""
    d = float(diameter)
    if d < 100.0:
        return 2.0
    if d <= 300.0:
        return 5.0
    return 10.0


def _clean(v):
    v = float(v)
    if abs(v) < 5e-13:
        v = 0.0
    return v


def _fmt(v):
    return f'{_clean(v):.4f}'

def plane_basis(normal):
    """Ортонормированный базис (u, v) плоскости, перпендикулярной оси."""
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    ref = np.array([1.0, 0.0, 0.0])
    if abs(n[0]) > 0.999:
        ref = np.array([0.0, 1.0, 0.0])
    u = ref - n * np.dot(ref, n)
    u = u / np.linalg.norm(u)
    v = np.cross(n, u)
    return u, v


def signed_delta(theta_a, theta_b, clockwise):
    """Знаковый угловой шаг от точки A к точке B в направлении обхода."""
    if clockwise:
        return -((theta_a - theta_b) % 360.0)
    return (theta_b - theta_a) % 360.0


def level_heights(length, levels):
    """Высоты уровней вдоль оси от заданного торца БЕЗ смещения:
    K уровней -> h_k = L * k / (K - 1); при одном уровне h = 0 (торец)."""
    L = float(length)
    K = int(levels)
    if L <= 0:
        raise ValueError('Длина должна быть больше нуля')
    if K < 1:
        raise ValueError('Количество уровней должно быть не меньше одного')
    if K == 1:
        return [0.0]
    return [L * k / (K - 1.0) for k in range(K)]


def build_points(cyl_type, face_center, axis, diameter, length, per_level,
                 levels, start_deg, sector_deg, clockwise, retract,
                 probe_r=0.0):
    """Рассчитывает точки касания, нормали и подлётные позиции.

    Порядок обхода: уровень целиком (по углам), затем следующий уровень.
    Уровни идут от заданного торца без смещения."""
    if cyl_type not in ('Наружный', 'Внутренний'):
        raise ValueError('Неизвестный тип цилиндра')
    a = np.asarray(axis, dtype=float)
    ln = float(np.linalg.norm(a))
    if ln < 1e-9:
        raise ValueError('Ось не может быть нулевым вектором')
    a = a / ln
    if diameter <= 0:
        raise ValueError('Диаметр должен быть больше нуля')
    if length <= 0:
        raise ValueError('Длина должна быть больше нуля')
    R = diameter / 2.0
    per_level = int(per_level)
    if per_level < 2:
        raise ValueError('Точек на уровень должно быть не меньше двух')
    levels = int(levels)
    if levels < 1:
        raise ValueError('Количество уровней должно быть не меньше одного')
    sector = float(sector_deg)
    if sector <= 0 or sector > 360.0 + 1e-9:
        raise ValueError('Сектор должен быть в диапазоне (0; 360]')
    retract = float(retract)
    if retract < 0:
        raise ValueError('Отступ не может быть отрицательным')
    try:
        probe_r = float(probe_r)
    except (TypeError, ValueError):
        probe_r = 0.0
    if probe_r < 0:
        probe_r = 0.0
    off = retract + probe_r

    hs = level_heights(length, levels)
    u, v = plane_basis(a)
    c = np.asarray(face_center, dtype=float)

    start = float(start_deg)
    sign = -1.0 if clockwise else 1.0
    if sector >= 360.0 - 1e-9:
        step = 360.0 / per_level
        thetas = [start + sign * step * i for i in range(per_level)]
    else:
        step = sector / (per_level - 1)
        thetas = [start + sign * step * i for i in range(per_level)]

    outward = cyl_type == 'Наружный'
    pts = []
    num = 0
    for li, h in enumerate(hs):
        for t in thetas:
            rad = math.radians(t)
            du, dv = math.cos(rad), math.sin(rad)
            d = du * u + dv * v
            pos = c + a * h + R * d
            nv = d if outward else -d
            rp = pos + off * nv
            ang = (t % 360.0 + 360.0) % 360.0
            if abs(ang - 360.0) < 1e-9:
                ang = 0.0
            num += 1
            pts.append({
                'num': num,
                'pos': pos,
                'normal': nv,
                'out': 1.0 if outward else -1.0,
                'retract': rp,
                'theta': ang,
                'h': h,
                'level': li,
            })
    return pts


def _seg_axis_gap(p1, p2, c0, a_unit, R, probe_r):
    """Минимальный зазор между отрезком (p1 -> p2) и осью цилиндра
    минус радиус цилиндра и радиус щупа. Отрезок и ось — скрещивающиеся
    прямые, расстояние считается аналитически (минимум квадратичной
    функции на отрезке)."""
    a_unit = np.asarray(a_unit, dtype=float)
    a_unit = a_unit / np.linalg.norm(a_unit)
    c0 = np.asarray(c0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    d = p2 - p1
    w0 = p1 - c0
    dd = float(np.dot(d, d))
    da = float(np.dot(d, a_unit))
    w0a = float(np.dot(w0, a_unit))
    w0d = float(np.dot(w0, d))
    w0w = float(np.dot(w0, w0))
    A_ = dd - da * da
    B_ = 2.0 * (w0d - w0a * da)
    C_ = w0w - w0a * w0a
    if A_ <= 1e-12:
        tmin = 0.0
    else:
        t0 = -B_ / (2.0 * A_)
        tmin = min(max(t0, 0.0), 1.0)
    dist = math.sqrt(max(C_ + B_ * tmin + A_ * tmin * tmin, 0.0))
    return dist - R - probe_r


def build_transitions(points, R, retract, outward, n_levels, sector_full,
                      clockwise, center, axis, probe_r=0.0):
    """Переходы между соседними активными точками.

    Внутри уровня — дуги (тип 'arc'): средняя точка лежит на радиусе
    подлёта посередине угла, на высоте уровня. Между уровнями — линейные
    переходы (тип 'line') от последней точки уровня к первой точке
    следующего. Замыкание уровня дугой — только если уровень один.
    Для каждого перехода считается зазор до детали."""
    if len(points) < 2:
        return []
    try:
        pr = max(float(probe_r), 0.0)
    except (TypeError, ValueError):
        pr = 0.0
    off = retract + pr
    ra = R + off if outward else R - off
    u, v = plane_basis(axis)
    a_unit = np.asarray(axis, dtype=float)
    a_unit = a_unit / np.linalg.norm(a_unit)
    c = np.asarray(center, dtype=float)

    by_level = {}
    for p in points:
        by_level.setdefault(p['level'], []).append(p)
    lvl_list = [by_level[k] for k in sorted(by_level)]

    trans = []
    for li, grp in enumerate(lvl_list):
        pairs = list(zip(grp, grp[1:]))
        if sector_full and n_levels == 1 and len(grp) >= 2:
            pairs.append((grp[-1], grp[0]))
        for A, B in pairs:
            d = signed_delta(A['theta'], B['theta'], clockwise)
            thm = A['theta'] + d / 2.0
            rad = math.radians(thm)
            mid = c + a_unit * A['h'] + ra * (
                math.cos(rad) * u + math.sin(rad) * v)
            trans.append({
                'type': 'arc', 'a': A, 'b': B,
                'ret_a': np.asarray(A['retract'], float),
                'ret_b': np.asarray(B['retract'], float),
                'mid': mid,
                'gap': retract,
                'level': li,
            })
    for i in range(len(lvl_list) - 1):
        A, B = lvl_list[i][-1], lvl_list[i + 1][0]
        if A is B:
            continue
        gap = _seg_axis_gap(A['retract'], B['retract'], c, a_unit,
                            R, pr)
        trans.append({
            'type': 'line', 'a': A, 'b': B,
            'ret_a': np.asarray(A['retract'], float),
            'ret_b': np.asarray(B['retract'], float),
            'mid': None,
            'gap': gap,
            'level': None,
        })
    return trans


def collision_gaps(points, R, retract, outward, n_levels, sector_full,
                   clockwise, center, axis, probe_r=0.0):
    """Список зазоров по переходам: (тип, №A, №B, зазор)."""
    trans = build_transitions(points, R, retract, outward, n_levels,
                              sector_full, clockwise, center, axis, probe_r)
    out = []
    for t in trans:
        out.append((t['type'], t['a']['num'], t['b']['num'], t['gap']))
    return out


def dmis_lines(cyl_num, cyl_type, face_center, axis, diameter, length,
               points, retract=0.0, move='Линейный', sector_full=True,
               n_levels=1, clockwise=False, probe_r=0.0):
    """Формирует строки DMIS-программы:

    F(CYL_N)=FEAT/CYLINDER,INNER|OUTER,CART,x,y,z,i,j,k,D,L
    MEAS/CYLINDER,F(CYL_N),<количество точек>
    SNSET/APPRCH,<отступ + радиус щупа>
    SNSET/RETRCT,<отступ + радиус щупа>
    PTMEAS/CART,x,y,z,i,j,k   (для каждой активной точки)
    GOTO/...                  (переходы между точками)
    ENDMES

    Координаты торца выводятся как введены. Точки измерения — строками
    PTMEAS/CART (без пересчёта в CYLINDER). Линейный переход: GOTO/ на
    подлётную позицию следующей точки. Дуговой: GOTO/ на точку отступа от
    измеренной точки, затем GOTO/ARC,середина дуги,точка над следующей.
    Переходы между уровнями — всегда линейные."""
    num = str(cyl_num).strip().replace(' ', '') or '1'
    ft = 'OUTER' if cyl_type == 'Наружный' else 'INNER'
    c = [_clean(vv) for vv in face_center]
    av = np.asarray(axis, dtype=float)
    ln = float(np.linalg.norm(av))
    if ln < 1e-9:
        ln = 1.0
    n = [_clean(vv) for vv in (av / ln)]
    try:
        pr_dmis = max(float(probe_r), 0.0)
    except (TypeError, ValueError):
        pr_dmis = 0.0
    ret = _fmt(retract + pr_dmis)
    lines = [
        f'F(CYL_{num})=FEAT/CYLINDER,{ft},CART,'
        f'{_fmt(c[0])},{_fmt(c[1])},{_fmt(c[2])},'
        f'{_fmt(n[0])},{_fmt(n[1])},{_fmt(n[2])},'
        f'{_fmt(diameter)},{_fmt(length)}',
        f'MEAS/CYLINDER,F(CYL_{num}),{len(points)}',
        f'SNSET/APPRCH,{ret}',
        f'SNSET/RETRCT,{ret}',
    ]
    outward = cyl_type == 'Наружный'
    R = diameter / 2.0
    trans = build_transitions(points, R, retract, outward, n_levels,
                              sector_full, clockwise, face_center, axis,
                              pr_dmis)
    by_a = {}
    for t in trans:
        by_a[id(t['a'])] = t
    for p in points:
        pos = [_clean(p['pos'][k]) for k in range(3)]
        nrm = [_clean(p['normal'][k]) for k in range(3)]
        lines.append('PTMEAS/CART,' + ','.join(_fmt(vv) for vv in pos + nrm))
        t = by_a.get(id(p))
        if t is None:
            continue
        if t['type'] == 'arc' and move == 'По дуге':
            lines.append('GOTO/' + ','.join(
                _fmt(_clean(t['ret_a'][k])) for k in range(3)))
            lines.append('GOTO/ARC,' + ','.join(
                _fmt(_clean(vv)) for vv in
                list(t['mid']) + list(t['ret_b'])))
        else:
            lines.append('GOTO/' + ','.join(
                _fmt(_clean(t['ret_b'][k])) for k in range(3)))
    lines.append('ENDMES')
    return lines


class App:
    def __init__(self, root):
        self.root = root
        root.title('Точки касания цилиндра — КИМ')
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        w = min(int(sw * 0.90), 1920)
        h = min(int(sh * 0.88), 1200)
        w = max(w, 760)
        h = max(h, 560)
        w = min(w, max(700, sw - 40))
        h = min(h, max(500, sh - 80))
        root.geometry(f'{w}x{h}+{max((sw - w) // 2, 0)}+'
                      f'{max((sh - h) // 2, 0)}')
        if sw < 1400 or sh < 900:
            try:
                root.state('zoomed')
            except Exception:
                pass
        mw = min(w, max(860, int(sw * 0.55)))
        mh = min(h, max(560, int(sh * 0.62)))
        root.minsize(mw, mh)
        ws = root.tk.call('tk', 'windowingsystem')
        fam = 'Segoe UI' if ws == 'win32' else 'DejaVu Sans'
        mofam = 'Consolas' if ws == 'win32' else 'DejaVu Sans Mono'
        try:
            dpi_f = max(root.winfo_fpixels('1i') / 96.0, 1.0)
        except Exception:
            dpi_f = 1.0
        self.dpi_f = dpi_f
        self.font_main = tkfont.Font(family=fam, size=10)
        self.font_bold = tkfont.Font(family=fam, size=10, weight='bold')
        self.font_mono = tkfont.Font(family=mofam, size=9)
        self.ui_f = 1.0
        self._mode = '2D'

        self.points = []
        self.deleted = set()
        self.sector_val = 360.0
        self.fit_span = 10.0
        self.cyl_num = '1'
        self._last_size = None
        self._grid_touched = False
        self._trans_cache = None

        self._build_style()
        self._build_panel()
        self._build_scene()
        self._build_table()
        self._build_status()
        self._bind_vars()
        self.redraw()

    # ---------------- интерфейс ----------------

    def _build_style(self):
        style = ttk.Style()
        try:
            style.theme_use('clam')
        except Exception:
            pass
        style.configure('.', font=self.font_main)
        style.configure('Treeview', font=self.font_mono,
                        rowheight=max(22, round(26 * self.ui_f)))
        style.configure('Treeview.Heading', font=self.font_bold)
        style.configure('TButton', font=self.font_main, padding=4)
        style.configure('TLabelframe.Label', font=self.font_bold)

    def _build_panel(self):
        # Панель в прокручиваемом контейнере: canvas + внутренний фрейм.
        # Колесо мыши над панелью листает её; над графиком и таблицей
        # работает их собственная обработка (зум/прокрутка).
        outer = ttk.Frame(self.root)
        outer.grid(row=0, column=0, sticky='nsw', padx=8, pady=8)
        outer.columnconfigure(0, weight=1)
        self._panel_prefix = str(outer) + '.'
        canvas = tk.Canvas(outer, highlightthickness=0,
                           yscrollincrement=24)
        canvas.grid(row=0, column=0, sticky='nsw')
        vsb = ttk.Scrollbar(outer, orient='vertical', command=canvas.yview)
        canvas.configure(yscrollcommand=vsb.set)
        vsb.grid(row=0, column=1, sticky='ns')
        inner = ttk.Frame(canvas)
        canvas.create_window((0, 0), window=inner, anchor='nw')
        self._pcanvas = canvas
        self._pinner = inner

        panel = ttk.LabelFrame(inner, text='Параметры')
        panel.grid(row=0, column=0, sticky='nsw')
        panel.columnconfigure(1, weight=1)
        self._row = 0

        def add(label, widget):
            ttk.Label(panel, text=label).grid(
                row=self._row, column=0, sticky='e', padx=(6, 4), pady=3)
            widget.grid(row=self._row, column=1, sticky='ew',
                        padx=(0, 6), pady=3)
            self._row += 1

        def add_sep():
            ttk.Separator(panel, orient='horizontal').grid(
                row=self._row, column=0, columnspan=2, sticky='ew', pady=4)
            self._row += 1

        def add_btn(text, cmd):
            ttk.Button(panel, text=text, command=cmd).grid(
                row=self._row, column=0, columnspan=2, sticky='ew',
                padx=6, pady=3)
            self._row += 1

        def add_check(text, var):
            ttk.Checkbutton(panel, text=text, variable=var).grid(
                row=self._row, column=0, columnspan=2, sticky='w',
                padx=6, pady=2)
            self._row += 1

        def entry(var, width=10):
            return ttk.Entry(panel, textvariable=var, width=width)

        self.type_var = tk.StringVar(value='Наружный')
        add('Тип', ttk.Combobox(panel, textvariable=self.type_var,
                                 values=('Наружный', 'Внутренний'),
                                 state='readonly', width=14))
        self.cyl_num_var = tk.StringVar(value='1')
        add('Номер цилиндра', entry(self.cyl_num_var))
        add_sep()

        self.x_var = tk.StringVar(value='0.0')
        self.y_var = tk.StringVar(value='0.0')
        self.z_var = tk.StringVar(value='0.0')
        add('Центр торца X', entry(self.x_var))
        add('Центр торца Y', entry(self.y_var))
        add('Центр торца Z', entry(self.z_var))
        self.i_var = tk.StringVar(value='0.0')
        self.j_var = tk.StringVar(value='0.0')
        self.k_var = tk.StringVar(value='1.0')
        add('Ось i', entry(self.i_var))
        add('Ось j', entry(self.j_var))
        add('Ось k', entry(self.k_var))
        add_sep()

        self.dia_var = tk.StringVar(value='80.0')
        self.len_var = tk.StringVar(value='50.0')
        self.cnt_var = tk.StringVar(value='8')
        self.lvl_var = tk.StringVar(value='2')
        self.start_var = tk.StringVar(value='0.0')
        self.sector_var = tk.StringVar(value='360.0')
        self.ret_var = tk.StringVar(value='5.0')
        self.probe_var = tk.StringVar(value='6.0')
        self.grid_var = tk.StringVar(value='2.0')
        add('Диаметр, мм', entry(self.dia_var))
        add('Длина, мм', entry(self.len_var))
        add('Точек на уровень', entry(self.cnt_var))
        add('Уровней', entry(self.lvl_var))
        add('Угол первой', entry(self.start_var))
        add('Сектор, °', entry(self.sector_var))
        add('Отступ, мм', entry(self.ret_var))
        add('Диаметр щупа, мм', entry(self.probe_var))
        add('Шаг сетки, мм', entry(self.grid_var))
        self.fmt_var = tk.StringVar(value='TXT (DMIS)')
        add('Формат', ttk.Combobox(panel, textvariable=self.fmt_var,
                                    values=('TXT (DMIS)', 'CSV', 'DXF'),
                                    state='readonly', width=14))
        add_sep()

        self.dir_var = tk.StringVar(value='Против часовой')
        add('Обход', ttk.Combobox(panel, textvariable=self.dir_var,
                                   values=('Против часовой', 'По часовой'),
                                   state='readonly', width=14))
        self.move_var = tk.StringVar(value='Линейный')
        add('Переход', ttk.Combobox(panel, textvariable=self.move_var,
                                     values=('Линейный', 'По дуге'),
                                     state='readonly', width=14))
        add_sep()

        self.click_var = tk.BooleanVar(value=True)
        self.traj_var = tk.BooleanVar(value=True)
        add_check('Удалять кликом по точке', self.click_var)
        add_check('Показать траекторию', self.traj_var)

        add_btn('Рассчитать', self.recalc)
        add_btn('Удалить выбранные', self.delete_selected)
        add_btn('Вернуть все точки', self.restore_all)
        add_btn('Сохранить…', self.export_file)
        add_btn('Сброс масштаба', self.on_reset)

        def _on_cfg(*_a):
            canvas.configure(scrollregion=canvas.bbox('all'))
            self._update_panel_width()

        inner.bind('<Configure>', _on_cfg)
        canvas.bind('<Configure>', _on_cfg)
        for seq in ('<MouseWheel>', '<Button-4>', '<Button-5>'):
            self.root.bind_all(seq, self._on_panel_wheel, add='+')
        self._update_panel_width()

    def _build_scene(self):
        self.scene_frame = ttk.LabelFrame(self.root,
                                          text='Предпросмотр (2D)')
        self.scene_frame.grid(row=0, column=1, sticky='nsew',
                              padx=8, pady=8)
        self.scene_frame.rowconfigure(0, weight=1)
        self.scene_frame.rowconfigure(1, weight=0)
        self.scene_frame.columnconfigure(0, weight=1)
        try:
            dpi = int(max(self.root.winfo_fpixels('1i'), 96.0))
        except Exception:
            dpi = 100
        self.fig = Figure(figsize=(6.2, 5.2), dpi=dpi)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.scene_frame)
        widget = self.canvas.get_tk_widget()
        widget.grid(row=0, column=0, sticky='nsew')
        self.canvas_widget = widget
        self.scene_frame.bind('<Configure>', self._on_resize)
        self.canvas.mpl_connect('scroll_event', self.on_wheel)
        self.canvas.mpl_connect('button_press_event', self.on_click)
        self.canvas.mpl_connect('pick_event', self.on_pick)

        self.uisc_var = tk.DoubleVar(value=100.0)
        bar = ttk.Frame(self.scene_frame)
        bar.grid(row=1, column=0, sticky='ew', padx=6, pady=(2, 4))
        ttk.Label(bar, text='Интерфейс, %').pack(side='left', padx=(0, 4))
        ttk.Scale(bar, from_=85.0, to=180.0, variable=self.uisc_var,
                  command=self._apply_ui_scale).pack(
            side='left', fill='x', expand=True)
        # Переключатель 2D/3D — «качелька» из двух связанных кнопок
        self.btn2d = tk.Button(bar, text='2D', width=5,
                               relief='sunken',
                               command=lambda: self._set_rocker('2D'))
        self.btn3d = tk.Button(bar, text='3D', width=5,
                               relief='raised',
                               command=lambda: self._set_rocker('3D'))
        self.btn2d.pack(side='left', padx=(8, 2))
        self.btn3d.pack(side='left')

    def _build_table(self):
        frame = ttk.LabelFrame(self.root, text='Точки')
        frame.grid(row=0, column=2, sticky='nsew', padx=8, pady=8)
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        cols = ('num', 'x', 'y', 'z', 'i', 'j', 'k', 'lvl', 'ang')
        headers = ('№', 'X', 'Y', 'Z', 'i', 'j', 'k', 'Ур.', 'Угол')
        self.tree = ttk.Treeview(frame, columns=cols, show='headings',
                                 height=20)
        widths = {'num': 40, 'x': 78, 'y': 78, 'z': 78,
                  'i': 58, 'j': 58, 'k': 58, 'lvl': 42, 'ang': 62}
        for c, h in zip(cols, headers):
            self.tree.heading(c, text=h)
            self.tree.column(c, width=widths[c], anchor='center',
                             stretch=True)
        self.tree.column('num', width=40, stretch=False)
        self.tree.column('lvl', width=42, stretch=False)
        self.tree.tag_configure('del', foreground=CLR_DEL)
        vsb = ttk.Scrollbar(frame, orient='vertical',
                            command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        vsb.grid(row=0, column=1, sticky='ns')
        self.tree.grid(row=0, column=0, sticky='nsew')
        self.tree.bind('<Double-Button-1>', lambda e: None)
        self.root.columnconfigure(1, weight=1)
        self.root.columnconfigure(2, weight=1)
        self.root.rowconfigure(0, weight=1)

    def _build_status(self):
        self.status_var = tk.StringVar(
            value='Задайте параметры и нажмите «Рассчитать»')
        ttk.Label(self.root, textvariable=self.status_var, relief='sunken',
                  anchor='w').grid(row=1, column=0, columnspan=3,
                                    sticky='ew', padx=8, pady=(0, 8))

    def _bind_vars(self):
        self.traj_var.trace_add('write', lambda *a: self.redraw())
        for var in (self.type_var, self.dir_var, self.cyl_num_var,
                    self.x_var, self.y_var, self.z_var,
                    self.i_var, self.j_var, self.k_var,
                    self.dia_var, self.len_var, self.cnt_var,
                    self.lvl_var, self.start_var, self.sector_var,
                    self.ret_var, self.probe_var, self.move_var):
            var.trace_add('write', self.recalc)

        def _grid_touched(*_a):
            self._grid_touched = True
            if self.points:
                self.redraw()

        self.grid_var.trace_add('write', _grid_touched)

    def _on_resize(self, event):
        if self._last_size == (event.width, event.height):
            return
        self._last_size = (event.width, event.height)
        self.fig.set_size_inches(max(event.width / self.fig.dpi, 2.5),
                                 max(event.height / self.fig.dpi, 2.0))
        self.canvas.draw_idle()

    def _apply_ui_scale(self, *args):
        try:
            pct = float(self.uisc_var.get())
        except (ValueError, TypeError, tk.TclError):
            return
        pct = min(max(pct, 85.0), 180.0)
        self.ui_f = pct / 100.0
        main = max(8, round(10 * self.ui_f))
        mono = max(8, round(9 * self.ui_f))
        self.font_main.configure(size=main)
        self.font_bold.configure(size=main)
        self.font_mono.configure(size=mono)
        self._update_panel_width()
        style = ttk.Style()
        style.configure('Treeview', font=self.font_mono,
                        rowheight=max(22, round(26 * self.ui_f)))
        style.configure('Treeview.Heading', font=self.font_bold)
        self.canvas.draw_idle()

    def _on_panel_wheel(self, event):
        """Колесо мыши: скролл панели, если курсор над ней; над графиком
        (зум) и таблицей (родная прокрутка) — их собственная обработка."""
        w = getattr(event, 'widget', None)
        if w is None:
            return
        path = str(w)
        if (path.startswith(str(self.canvas_widget))
                or path.startswith(str(self.tree))):
            return
        if isinstance(w, ttk.Combobox):
            return
        if not path.startswith(self._panel_prefix):
            return
        delta = getattr(event, 'delta', 0)
        num = getattr(event, 'num', 0)
        if delta:
            up = delta > 0
        elif num in (4, 5):
            up = num == 4
        else:
            return
        self._panel_scroll(up)

    def _panel_scroll(self, up):
        c = self._pcanvas
        try:
            top, bottom = c.yview()
        except Exception:
            return
        if not (top > 0.0 or bottom < 1.0):
            return
        try:
            c.yview_scroll(-3 if up else 3, 'units')
        except Exception:
            pass

    def _update_panel_width(self, *_a):
        """Ширина панели учитывается в минимальном размере окна,
        чтобы подписи не наплывали на поля при любом масштабе шрифта."""
        try:
            w = self._pinner.winfo_reqwidth() + 8
            self.root.columnconfigure(0, minsize=w)
            sw = self.root.winfo_screenwidth()
            sh = self.root.winfo_screenheight()
            h = max(self.root.winfo_reqheight() + 30, 560)
            self.root.minsize(min(w + 40, max(860, int(sw * 0.55))),
                              min(h, max(560, int(sh * 0.62))))
        except Exception:
            pass

    def _set_rocker(self, mode):
        """Качелька 2D/3D: нажатая сторона утоплена."""
        if mode not in ('2D', '3D'):
            return
        self.btn2d.configure(relief='sunken' if mode == '2D' else 'raised')
        self.btn3d.configure(relief='raised' if mode == '2D' else 'sunken')
        self._set_view_mode(mode)

    def _set_view_mode(self, mode=None):
        """Переключение предпросмотра 2D <-> 3D с пересозданием осей."""
        if mode is None:
            mode = self._mode
        if mode not in ('2D', '3D') or mode == self._mode:
            return
        self._mode = mode
        try:
            self.scene_frame.configure(text=f'Предпросмотр ({mode})')
        except Exception:
            pass
        self.fig.clf()
        if mode == '3D':
            self.ax = self.fig.add_subplot(111, projection='3d')
            try:
                self.ax.view_init(elev=24.0, azim=-55.0)
            except Exception:
                pass
        else:
            self.ax = self.fig.add_subplot(111)
        if self.points:
            self.fit_view(redraw=False)
        self.redraw()

    # ---------------- логика ----------------

    def _f(self, var):
        return float(str(var.get()).strip().replace(',', '.'))

    def _probe_r(self):
        try:
            r = self._f(self.probe_var) / 2.0
        except (ValueError, TypeError):
            return 0.0
        if not (r > 0):
            return 0.0
        return r

    def _sector_full(self):
        return self.sector_val >= 360.0 - 1e-9

    def _n_levels(self):
        return max(int(self._f(self.lvl_var)), 1)

    def _R(self):
        return self._f(self.dia_var) / 2.0

    def recalc(self, *args):
        self._trans_cache = None
        try:
            face = (self._f(self.x_var), self._f(self.y_var),
                    self._f(self.z_var))
            axis = (self._f(self.i_var), self._f(self.j_var),
                    self._f(self.k_var))
            self.sector_val = self._f(self.sector_var)
            num = str(self.cyl_num_var.get()).strip()
            self.cyl_num = num if num else '1'
            self.points = build_points(
                self.type_var.get(), face, axis,
                self._f(self.dia_var), self._f(self.len_var),
                self._f(self.cnt_var), self._f(self.lvl_var),
                self._f(self.start_var), self.sector_val,
                self.dir_var.get() == 'По часовой', self._f(self.ret_var),
                self._probe_r())
            if (self.move_var.get() == 'По дуге'
                    and self.type_var.get() == 'Внутренний'
                    and self._f(self.ret_var) + self._probe_r()
                    >= self._f(self.dia_var) / 2.0):
                raise ValueError('Для дугового перехода отступ + радиус щупа '
                                 'должен быть меньше радиуса цилиндра')
            if not self._grid_touched:
                try:
                    self.grid_var.set(
                        f'{default_grid_step(self._f(self.dia_var)):g}')
                    self._grid_touched = False
                except (ValueError, TypeError):
                    pass
            self.deleted = set()
            self.refresh_table()
            self.fit_view(redraw=False)
            self.redraw()
            if not args:
                self._warn_collision()
        except (ValueError, TypeError) as e:
            self.status_var.set(f'Ошибка: {e}')

    def _transitions(self):
        if self._trans_cache is None:
            self._trans_cache = build_transitions(
                self.active_points(), self._R(), self._f(self.ret_var),
                self.type_var.get() == 'Наружный', self._n_levels(),
                self._sector_full(),
                self.dir_var.get() == 'По часовой',
                (self._f(self.x_var), self._f(self.y_var),
                 self._f(self.z_var)),
                (self._f(self.i_var), self._f(self.j_var),
                 self._f(self.k_var)),
                self._probe_r())
        return self._trans_cache

    def collision_gaps(self):
        if not self.points:
            return []
        return collision_gaps(
            self.active_points(), self._R(), self._f(self.ret_var),
            self.type_var.get() == 'Наружный', self._n_levels(),
            self._sector_full(),
            self.dir_var.get() == 'По часовой',
            (self._f(self.x_var), self._f(self.y_var),
             self._f(self.z_var)),
            (self._f(self.i_var), self._f(self.j_var),
             self._f(self.k_var)),
            self._probe_r())

    def _gap_text(self):
        gaps = self.collision_gaps()
        if not gaps:
            return ''
        gmin = min(g for *_r, g in gaps)
        if gmin < GAP_MIN:
            return f' | СТОЛКНОВЕНИЕ: зазор {gmin:.2f} мм < {GAP_MIN:g} мм'
        return f' | мин. зазор {gmin:.2f} мм'

    def _warn_collision(self):
        gaps = self.collision_gaps()
        bad = [(n1, n2, g) for _t, n1, n2, g in gaps if g < GAP_MIN]
        if not bad:
            return
        text = 'Зазор меньше 0.5 мм на переходах:\n' + '\n'.join(
            f'  {n1} -> {n2}: {g:.2f} мм' for n1, n2, g in bad)
        messagebox.showwarning('Столкновение щупа', text)

    def update_status(self):
        total = len(self.points)
        act = total - len(self.deleted)
        try:
            lv = self._n_levels()
        except (ValueError, TypeError):
            lv = '-'
        self.status_var.set(
            f'Цилиндр №{self.cyl_num} | уровней: {lv} | '
            f'всего точек: {total} | активных: {act} | '
            f'удалено: {total - act}' + self._gap_text())

    def active_points(self):
        return [p for k, p in enumerate(self.points)
                if k not in self.deleted]

    def refresh_table(self):
        self.tree.delete(*self.tree.get_children())
        for p in self.points:
            idx = p['num'] - 1
            tag = ('del',) if idx in self.deleted else ()
            self.tree.insert('', 'end', iid=str(idx), tags=tag, values=(
                p['num'],
                _fmt(p['pos'][0]), _fmt(p['pos'][1]), _fmt(p['pos'][2]),
                _fmt(p['normal'][0]), _fmt(p['normal'][1]),
                _fmt(p['normal'][2]),
                p['level'] + 1,
                f"{p['theta']:.2f}"))
        self.update_status()

    def fit_view(self, redraw=True):
        if not self.points:
            return
        if self._mode == '3D':
            arr = np.array([p['pos'] for p in self.points]
                           + [p['retract'] for p in self.points])
            lo, hi = arr.min(0), arr.max(0)
            span = float(max(hi - lo))
            pad = max(span * 0.15, 5.0)
            ctr = (lo + hi) / 2.0
            s = span / 2.0 + pad
            self.ax.set_xlim(ctr[0] - s, ctr[0] + s)
            self.ax.set_ylim(ctr[1] - s, ctr[1] + s)
            self.ax.set_zlim(ctr[2] - s, ctr[2] + s)
            try:
                self.ax.set_box_aspect((1.0, 1.0, 1.0))
            except Exception:
                pass
            self.fit_span = 2.0 * s
        else:
            thetas = [p['theta'] for p in self.points]
            hs = [p['h'] for p in self.points]
            x0, x1 = min(thetas), max(thetas)
            y0, y1 = min(hs), max(hs)
            if abs(x1 - x0) < 1e-9:
                x0, x1 = x0 - 5.0, x1 + 5.0
            if abs(y1 - y0) < 1e-9:
                y0, y1 = y0 - 5.0, y1 + 5.0
            mx = max((x1 - x0) * 0.08, 8.0)
            my = max((y1 - y0) * 0.08, 5.0)
            self.ax.set_xlim(x0 - mx, x1 + mx)
            self.ax.set_ylim(y0 - my, y1 + my)
            self.fit_span = (x1 + mx) - (x0 - mx)
        if redraw:
            self.canvas.draw_idle()

    def on_reset(self):
        try:
            self.fit_view(redraw=True)
        except Exception:
            pass

    def on_wheel(self, event):
        delta = getattr(event, 'delta', 0)
        button = getattr(event, 'button', 0)
        if delta:
            up = delta > 0
        elif button in (4, 5):
            up = button == 4
        else:
            return
        f = 0.85 if up else 1.0 / 0.85
        if self._mode == '3D':
            self._zoom_3d(f)
            return
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        span = (x1 - x0) * f
        if span < self.fit_span * 0.02 or span > self.fit_span * 40.0:
            return
        if event.xdata is None or event.ydata is None:
            cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        else:
            cx, cy = event.xdata, event.ydata
        self.ax.set_xlim(cx - span / 2.0, cx + span / 2.0)
        h = (y1 - y0) * f
        self.ax.set_ylim(cy - h / 2.0, cy + h / 2.0)
        self.canvas.draw_idle()

    def _zoom_3d(self, f):
        """Колесо мыши: масштабирование 3D-сцены (равномерно по осям)."""
        ax = self.ax
        try:
            lims = (ax.get_xlim(), ax.get_ylim(), ax.get_zlim())
            ctr = [0.5 * (lo + hi) for lo, hi in lims]
            half = [0.5 * (hi - lo) for lo, hi in lims]
            span0 = max(half)
            if span0 <= 0:
                return
            span = max(h * f for h in half)
            if span < span0 * 0.02 or span > span0 * 40.0:
                return
            for setter, cc in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim),
                                  ctr):
                setter(cc - span / 2.0, cc + span / 2.0)
        except Exception:
            return
        self.canvas.draw_idle()

    def _click_target(self, x, y):
        """Ближайшая цель клика в 2D: ('restore', idx), ('delete', idx)
        или None. Крестик удалённой точки имеет приоритет."""
        span = self.ax.get_xlim()[1] - self.ax.get_xlim()[0]
        tol = 0.04 * span
        best_c, bd_c = None, tol
        for idx, p in enumerate(self.points):
            if idx in self.deleted:
                d = math.hypot(p['theta'] - x, p['h'] - y)
                if d < bd_c:
                    best_c, bd_c = idx, d
        if best_c is not None:
            return 'restore', best_c
        best_a, bd_a = None, tol
        for idx, p in enumerate(self.points):
            if idx in self.deleted:
                continue
            d = math.hypot(p['theta'] - x, p['h'] - y)
            if d < bd_a:
                best_a, bd_a = idx, d
        if best_a is not None:
            return 'delete', best_a
        return None

    def on_click(self, event):
        if self._mode != '2D':
            return
        if not self.click_var.get():
            return
        if event.xdata is None or event.ydata is None or not self.points:
            return
        target = self._click_target(event.xdata, event.ydata)
        if target is None:
            return
        kind, idx = target
        if kind == 'restore':
            self.deleted.discard(idx)
        elif kind == 'delete':
            self.deleted.add(idx)
        self.refresh_table()
        self.redraw()
        self._warn_collision()

    def on_pick(self, event):
        """Клик по крестику удалённой точки возвращает её; клик по активной
        точке в 3D удаляет её. Индексы художника переводятся в номера
        исходных точек через карту _ct_idx художника."""
        if not self.click_var.get():
            return
        role = getattr(event.artist, '_ct_role', None)
        if role not in ('deleted', 'active'):
            return
        idx_map = getattr(event.artist, '_ct_idx', None) or []
        changed = False
        for i in (getattr(event, 'ind', None) or ()):
            try:
                gi = idx_map[int(i)]
            except (IndexError, TypeError, ValueError):
                continue
            if role == 'deleted':
                if gi in self.deleted:
                    self.deleted.discard(gi)
                    changed = True
            elif self._mode == '3D':
                if 0 <= gi < len(self.points) and gi not in self.deleted:
                    self.deleted.add(gi)
                    changed = True
        if changed:
            self.refresh_table()
            self.redraw()
            self._warn_collision()

    def delete_selected(self):
        for iid in self.tree.selection():
            try:
                self.deleted.add(int(iid))
            except (ValueError, TypeError):
                pass
        self.refresh_table()
        self.redraw()
        self._warn_collision()

    def restore_all(self):
        self.deleted = set()
        self.refresh_table()
        self.redraw()
        self._warn_collision()

    # ---------------- отрисовка (2D-развёртка / 3D) ----------------

    def redraw(self):
        self._trans_cache = None
        if self._mode == '3D':
            self._redraw_3d()
            return
        ax = self.ax
        ax.clear()
        try:
            ax.tick_params(labelsize=max(6, round(8 * self.ui_f)))
        except Exception:
            pass
        fsize = max(7, round(9 * self.ui_f))
        try:
            ax.set_xlabel('Угол, °', fontsize=fsize)
            ax.set_ylabel('Высота, мм', fontsize=fsize)
        except Exception:
            pass
        if not self.points:
            ax.text(0.5, 0.5, 'Нет данных', transform=ax.transAxes,
                    ha='center', va='center',
                    fontsize=max(9, round(12 * self.ui_f)), color='#888888')
            self.canvas.draw_idle()
            return
        step = None
        try:
            step = self._f(self.grid_var)
            if not (step > 0):
                step = None
        except (ValueError, TypeError):
            step = None
        if step is None:
            try:
                step = default_grid_step(self._f(self.dia_var))
            except (ValueError, TypeError):
                step = 2.0
        ax.xaxis.set_major_locator(ticker.MultipleLocator(max(step, 5.0)))
        ax.yaxis.set_major_locator(ticker.MultipleLocator(step))
        ax.grid(True, ls=':', lw=0.6, alpha=0.6)

        # торцы цилиндра — горизонтальные линии развёртки
        try:
            L = self._f(self.len_var)
        except (ValueError, TypeError):
            L = 0.0
        xl = ax.get_xlim()
        ax.plot([xl[0], xl[1]], [0.0, 0.0], color=CLR_CIRC, lw=1.2)
        ax.plot([xl[0], xl[1]], [L, L], color=CLR_CIRC, lw=1.2)

        act = self.active_points()
        act_idx = [k for k, p in enumerate(self.points)
                   if k not in self.deleted]
        del_idx = [k for k, p in enumerate(self.points)
                   if k in self.deleted]

        # траектория: внутри уровня — горизонтальные отрезки,
        # между уровнями — наклонные
        if self.traj_var.get() and len(act) >= 2:
            bad = {(n1, n2) for _t, n1, n2, g in self.collision_gaps()
                   if g < GAP_MIN}
            for t in self._transitions():
                hit = (t['a']['num'], t['b']['num']) in bad
                col = CLR_HIT if hit else (CLR_ARC if t['type'] == 'arc'
                                           else CLR_TRAJ)
                ax.plot([t['a']['theta'], t['b']['theta']],
                        [t['a']['h'], t['b']['h']],
                        color=col, lw=1.2)

        # активные точки
        xs = [p['theta'] for p in act]
        ys = [p['h'] for p in act]
        if act:
            art, = ax.plot(xs, ys, 'o', color=CLR_POINT, ms=6,
                           picker=6)
            art._ct_role = 'active'
            art._ct_idx = list(act_idx)
            for p in act:
                ax.annotate(str(p['num']),
                            (p['theta'], p['h']),
                            textcoords='offset points', xytext=(5, 4),
                            fontsize=max(6, round(8 * self.ui_f)),
                            color=CLR_POINT)

        # крестики удалённых точек
        if del_idx:
            dx = [self.points[k]['theta'] for k in del_idx]
            dy = [self.points[k]['h'] for k in del_idx]
            art, = ax.plot(dx, dy, 'x', color=CLR_DEL, ms=9, mew=2,
                           picker=6)
            art._ct_role = 'deleted'
            art._ct_idx = list(del_idx)

        try:
            dia = self._f(self.dia_var)
            ax.set_title(
                f'Цилиндр №{self.cyl_num} | Ø{dia:g} мм | '
                f'активных {len(act)} из {len(self.points)}',
                fontsize=max(7, round(9 * self.ui_f)))
        except (ValueError, TypeError):
            pass
        self.canvas.draw_idle()

    def _redraw_3d(self):
        ax = self.ax
        ax.clear()
        try:
            ax.tick_params(labelsize=max(6, round(8 * self.ui_f)))
        except Exception:
            pass
        fsize = max(7, round(9 * self.ui_f))
        try:
            ax.set_xlabel('X, мм', fontsize=fsize)
            ax.set_ylabel('Y, мм', fontsize=fsize)
            ax.set_zlabel('Z, мм', fontsize=fsize)
        except Exception:
            pass
        if not self.points:
            ax.text2D(0.5, 0.5, 'Нет данных', transform=ax.transAxes,
                      ha='center', va='center',
                      fontsize=max(9, round(12 * self.ui_f)),
                      color='#888888')
            self.canvas.draw_idle()
            return
        try:
            c = np.array([self._f(self.x_var), self._f(self.y_var),
                          self._f(self.z_var)], float)
            a = np.array([self._f(self.i_var), self._f(self.j_var),
                          self._f(self.k_var)], float)
            a = a / np.linalg.norm(a)
            R = self._R()
            L = self._f(self.len_var)
        except (ValueError, TypeError):
            self.canvas.draw_idle()
            return
        u, v = plane_basis(a)

        # корпус цилиндра: сечения + образующие
        th = np.linspace(0.0, 2.0 * np.pi, 48)
        n_slices = 7
        for k in range(n_slices + 1):
            h = L * k / n_slices
            ring = c + a * h + R * (np.cos(th)[:, None] * u
                                    + np.sin(th)[:, None] * v)
            ax.plot(ring[:, 0], ring[:, 1], ring[:, 2],
                    color=CLR_CIRC, lw=0.6, alpha=0.5)
        n_gen = 12
        for k in range(n_gen):
            ang = 2.0 * np.pi * k / n_gen
            d = math.cos(ang) * u + math.sin(ang) * v
            line = np.array([c + a * hh + R * d
                             for hh in np.linspace(0.0, L, 10)])
            ax.plot(line[:, 0], line[:, 1], line[:, 2],
                    color=CLR_CONN, lw=0.4, alpha=0.35)
        # ось
        ax.plot(*zip(c, c + a * L), color=CLR_CONN, lw=1.0, ls='--')

        act = self.active_points()
        act_idx = [k for k, p in enumerate(self.points)
                   if k not in self.deleted]
        del_idx = [k for k, p in enumerate(self.points)
                   if k in self.deleted]

        # траектория
        if self.traj_var.get() and len(act) >= 2:
            bad = {(n1, n2) for _t, n1, n2, g in self.collision_gaps()
                   if g < GAP_MIN}
            for t in self._transitions():
                hit = (t['a']['num'], t['b']['num']) in bad
                if t['type'] == 'arc':
                    dth = math.radians(t['b']['theta']
                                       - t['a']['theta'])
                    ts = np.linspace(0.0, dth, 33)
                    ra = R + self._f(self.ret_var) + self._probe_r() \
                        if self.type_var.get() == 'Наружный' \
                        else R - self._f(self.ret_var) - self._probe_r()
                    base = t['a']['theta']
                    ang = np.radians(base) + ts
                    arc = c + a * t['a']['h'] + ra * (
                        np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v)
                    ax.plot(arc[:, 0], arc[:, 1], arc[:, 2],
                            color=CLR_HIT if hit else CLR_ARC, lw=1.2)
                else:
                    ax.plot(*zip(t['ret_a'], t['ret_b']),
                            color=CLR_HIT if hit else CLR_TRAJ, lw=1.2)

        if act:
            P = np.array([p['pos'] for p in act])
            Q = np.array([p['retract'] for p in act])
            art = ax.scatter(P[:, 0], P[:, 1], P[:, 2],
                             color=CLR_POINT, s=28, picker=6)
            art._ct_role = 'active'
            art._ct_idx = list(act_idx)
            # нормали и подлётные позиции
            for k, p in enumerate(act):
                ax.plot(*zip(p['pos'], p['retract']),
                        color=CLR_NORM, lw=0.8, alpha=0.7)
            ax.scatter(Q[:, 0], Q[:, 1], Q[:, 2],
                       color=CLR_FREE, s=14, alpha=0.9)
            for p in act:
                ax.text(p['pos'][0], p['pos'][1], p['pos'][2],
                        str(p['num']),
                        fontsize=max(6, round(8 * self.ui_f)),
                        color=CLR_POINT)

        if del_idx:
            D = np.array([self.points[k]['pos'] for k in del_idx])
            art = ax.scatter(D[:, 0], D[:, 1], D[:, 2], marker='x',
                             color=CLR_DEL, s=70, picker=6)
            art._ct_role = 'deleted'
            art._ct_idx = list(del_idx)

        try:
            dia = self._f(self.dia_var)
            ax.set_title(
                f'Цилиндр №{self.cyl_num} | Ø{dia:g} мм | '
                f'активных {len(act)} из {len(self.points)}',
                fontsize=max(7, round(9 * self.ui_f)))
        except (ValueError, TypeError):
            pass
        self.canvas.draw_idle()

    # ---------------- экспорт ----------------

    def _rows_for_export(self):
        rows = []
        for p in self.active_points():
            rows.append([self.cyl_num, p['num'], p['level'] + 1]
                        + [_clean(p['pos'][k]) for k in range(3)]
                        + [_clean(p['normal'][k]) for k in range(3)]
                        + [round(p['theta'], 4)])
        return rows

    def export_file(self):
        if not self.points:
            messagebox.showinfo('Экспорт', 'Нет данных для экспорта')
            return
        fmt = self.fmt_var.get()
        if fmt == 'DXF':
            ext, ft = '.dxf', [('DXF', '*.dxf')]
        elif fmt.startswith('TXT'):
            fmt = 'TXT (DMIS)'
            ext, ft = '.txt', [('TXT (DMIS)', '*.txt')]
        else:
            fmt = 'CSV'
            ext, ft = '.csv', [('CSV', '*.csv')]
        fname = filedialog.asksaveasfilename(
            defaultextension=ext, title='Сохранить точки',
            filetypes=ft + [('Все файлы', '*.*')])
        if not fname:
            return
        try:
            if fmt == 'DXF':
                self._save_dxf(fname)
            elif fmt.startswith('TXT'):
                self._save_dmis(fname)
            else:
                self._save_table(fname, ';')
            self.status_var.set(f'Сохранено ({fmt}): {fname}')
        except (OSError, ValueError) as e:
            messagebox.showerror('Экспорт',
                                 f'Не удалось сохранить файл: {e}')

    def _save_dmis(self, fname):
        try:
            face = (self._f(self.x_var), self._f(self.y_var),
                    self._f(self.z_var))
            axis = (self._f(self.i_var), self._f(self.j_var),
                    self._f(self.k_var))
            dia = self._f(self.dia_var)
            L = self._f(self.len_var)
        except (ValueError, TypeError):
            raise ValueError('некорректные центр/ось/диаметр/длина')
        try:
            retract = self._f(self.ret_var)
        except (ValueError, TypeError):
            retract = 0.0
        lines = dmis_lines(self.cyl_num, self.type_var.get(), face, axis,
                           dia, L, self.active_points(), retract,
                           probe_r=self._probe_r(),
                           move=self.move_var.get(),
                           sector_full=self._sector_full(),
                           n_levels=self._n_levels(),
                           clockwise=self.dir_var.get() == 'По часовой')
        with open(fname, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')

    def _save_table(self, fname, delim):
        with open(fname, 'w', newline='', encoding='utf-8-sig') as f:
            w = csv.writer(f, delimiter=delim)
            w.writerow(['Cylinder', 'Num', 'Level', 'X', 'Y', 'Z',
                        'i', 'j', 'k', 'Angle_deg'])
            for row in self._rows_for_export():
                w.writerow(row)

    def _save_dxf(self, fname):
        """DXF R12: точки касания как POINT на слое CYL_<номер>;
        номинальный цилиндр — окружности обоих торцов на слое
        CYL_<номер>_NOMINAL."""
        try:
            R = self._R()
            L = self._f(self.len_var)
            c = np.array([self._f(self.x_var), self._f(self.y_var),
                          self._f(self.z_var)], float)
            a = np.array([self._f(self.i_var), self._f(self.j_var),
                          self._f(self.k_var)], float)
            a = a / np.linalg.norm(a)
        except (ValueError, TypeError, np.linalg.LinAlgError):
            R, L, c, a = 0.0, 0.0, np.zeros(3), np.array([0.0, 0.0, 1.0])
        layer = 'CYL_' + str(self.cyl_num)
        layer_nom = layer + '_NOMINAL'
        out = ['0', 'SECTION', '2', 'ENTITIES']
        for h in (0.0, L):
            cc = c + a * h
            out += ['0', 'CIRCLE', '8', layer_nom,
                    '10', f'{_clean(cc[0]):.6f}',
                    '20', f'{_clean(cc[1]):.6f}',
                    '30', f'{_clean(cc[2]):.6f}',
                    '40', f'{R:.6f}']
        for p in self.active_points():
            out += ['0', 'POINT', '8', layer,
                    '10', f"{_clean(p['pos'][0]):.6f}",
                    '20', f"{_clean(p['pos'][1]):.6f}",
                    '30', f"{_clean(p['pos'][2]):.6f}"]
        out += ['0', 'ENDSEC', '0', 'EOF']
        with open(fname, 'w', encoding='utf-8') as f:
            f.write('\n'.join(out) + '\n')


def _set_dpi_awareness():
    """DPI-awareness: на мониторах с масштабом 125/150% шрифты чёткие,
    размеры окна считаются от реального разрешения."""
    import sys
    if sys.platform != 'win32':
        return
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def main():
    _set_dpi_awareness()
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == '__main__':
    main()
