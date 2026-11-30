# Влияние квантового шума и глубины схемы на обучение QNN

Воспроизводимое численное исследование: как число кубитов, глубина вариационной
схемы и уровень деполяризующего шума влияют на accuracy, loss, величину градиентов
и обучаемость Quantum Neural Network (VQC) в сравнении с классической нейросетью
того же размера. Все результаты получены на **симуляторе** (PennyLane), не на реальном
квантовом процессоре.

* Статья (PDF, англ.): [Research_Paper_QNN_Noise_and_Circuit_Depth.pdf](Research_Paper_QNN_Noise_and_Circuit_Depth.pdf)
* Редактируемый исходник статьи: [REPORT.md](REPORT.md)

## Главные результаты (подробно — в статье)

| Вопрос | Результат |
|---|---|
| Глубина | L = 1: 66.8 % (почти baseline 63.2 %); L = 2: 89.1 %; дальше до L = 8 без значимых изменений |
| Шум (4 кубита, L = 3) | accuracy не меняется до p = 2 %; −1.9 п.п. при 5 % (p = 0.020); −5.8 п.п. при 10 % (p = 0.005). Loss растёт значимо уже с p = 0.1 % |
| Шум × глубина | штраф от шума пропорционален глубине: +0.0073 nats на слой на 1 % шума (p < 10⁻⁵) |
| Градиенты при шуме | затухают как (1 − 4p/3)^k, k растёт на ≈ 3.01 на слой = средний вес Паули-строки на 4 кубитах |
| Barren plateau (без шума) | Var(∂C/∂θ) ∝ ≈ 2^(−0.95 n) для n = 2…8; Var(C) ≈ 1/(2ⁿ+1) при L ≥ 12. Согласуется с теорией, но **не доказывает** плато (только 4 точки по n) |
| MLP vs QNN | MLP 96.5 % vs QNN 88.6 % (Δ = 7.9 ± 3.9 п.п., p = 0.005), в 22–180 раз быстрее. **Квантового преимущества не обнаружено** |

## Установка

Нужен Python 3.11+ (проверено на 3.14.0, Windows 11).

```powershell
python -m venv C:\venvs\qnn
```
```powershell
C:\venvs\qnn\Scripts\python.exe -m pip install -r requirements.txt
```

> Создавайте venv по **короткому пути**: если путь длиннее 260 символов, Pillow
> (зависимость matplotlib) не загружает DLL (`ImportError: DLL load failed … _imaging`).

## Запуск

```powershell
C:\venvs\qnn\Scripts\python.exe main.py --experiment smoke
```
```powershell
C:\venvs\qnn\Scripts\python.exe main.py --experiment all
```

| Команда `--experiment` | Что делает | Время* | Результаты в `results/` |
|---|---|---|---|
| `smoke` | проверки данных, моделей, симуляторов + 2-эпохное обучение + воспроизводимость | ~5 с | консоль |
| `classical` | A: MLP n-4-1, n = 2,4,6,8 | 8 с | `classical_*.csv` |
| `depth` | B: QNN 4 кубита, L = 1,2,3,4,6,8, p = 0 | 110 с | `depth_*.csv` |
| `qubits` | E: QNN n = 2,4,6,8, L = 3, p = 0 | 84 с | `qubits_*.csv` |
| `barren` | barren plateau: n = 2…8 × L = 1…20 × local/global, 200 выборок | 215 с | `barren_plateau_*.csv` |
| `noise` | C: QNN 4 кубита, L = 3, p = 0…10 % (`default.mixed`) | 757 с | `noise_*.csv` |
| `noise_depth` | D: L = 1…8 × p = 0…2 % | 3 236 с | `noise_depth_*.csv` |
| `barren_noise` | градиенты при шуме, 4 кубита, L = 1…20, 100 выборок | 153 с | `barren_noise_*.csv` |
| `robustness` | гауссов шум на входе, MLP vs QNN | 8 с | `robustness_*.csv` |
| `audit` | NaN/Inf, дубли, покрытие плана, повторное обучение = сохранённому | ~15 с | консоль |
| `analysis` | парные t-тесты, 95 % CI, OLS noise × depth, подгонки экспонент | ~3 с | `analysis_*.csv`, `analysis_summary.txt` |
| `plots` | все графики (PNG + PDF) | ~20 с | `plots/` |
| `all` | всё по порядку | ~1.5 ч | |

\*AMD Ryzen 5 5600H, 6 параллельных процессов (`--workers 6`), питание от сети.

**Продолжение после остановки.** Каждое обучение сразу дописывается в `results/runs.csv`;
повторный запуск пропускает готовые конфигурации (ключ `run_key`).

**Перезапуск эксперимента** (например, если замер времени испорчен):
```powershell
C:\venvs\qnn\Scripts\python.exe main.py --experiment noise --rerun "reason"
```
Старые строки не удаляются, а переносятся в `results/superseded_runs.csv` с указанной
причиной; после переобучения печатается сравнение метрик со старыми.

**Сборка PDF-статьи** из `REPORT.md` (нужен Microsoft Edge — есть в Windows 10/11):
```powershell
C:\venvs\qnn\Scripts\python.exe -m pip install -r requirements-paper.txt
```
```powershell
C:\venvs\qnn\Scripts\python.exe build_paper.py
```

## Структура проекта

```
quantum_research/
├── config.py            все параметры: сетки, seed, гиперпараметры, число процессов
├── data.py              breast cancer → split → StandardScaler → PCA(n) → [0, π]; majority baseline
├── classical_model.py   MLP n → 4 (tanh) → 1 (sigmoid)
├── quantum_model.py     VQC: RY(x) → L × [RY, RZ, кольцо CNOT, шум] → ⟨Z₀⟩
├── training.py          ОБЩИЙ цикл обучения и Adam для обеих моделей
├── metrics.py           BCE, accuracy, статистика градиентов, mean/std/CI, t-тест, OLS
├── experiments.py       эксперименты A–E, barren plateau, robustness; resume; --rerun
├── checks.py            smoke test и аудит результатов
├── analysis.py          статистический анализ
├── plots.py             графики (только из CSV)
├── main.py              CLI
├── build_paper.py       REPORT.md → PDF
├── requirements.txt / requirements-paper.txt
├── README.md, REPORT.md, Research_Paper_QNN_Noise_and_Circuit_Depth.pdf
├── results/
│   ├── runs.csv                     все 200 обучений (1 строка = модель + seed)
│   ├── training_history.csv         кривые обучения по эпохам
│   ├── <exp>_results.csv            строки эксперимента по seed
│   ├── <exp>_summary.csv            mean / std / count / 95 % CI по seed
│   ├── barren_*_samples.csv         градиенты по каждой случайной выборке
│   ├── analysis_*.csv               тесты, подгонки, OLS, затухание градиентов
│   ├── superseded_runs.csv          35 строк первого прогона C (испорченное время)
│   ├── params/                      обученные параметры (.npy)
│   ├── logs/                        логи запусков
│   ├── environment.json, timings.json
└── plots/                           22 графика × (PNG + PDF)
```

Файлы, которых не было в исходном плане, и зачем они нужны:
* **training.py** — цикл обучения вынесен из моделей, чтобы MLP и QNN гарантированно
  обучались одним и тем же кодом.
* **checks.py** — проверки не принадлежат ни одной модели и запускаются до тяжёлых экспериментов.
* **analysis.py** — статистика как отдельный шаг pipeline: эксперименты → статистика → графики.
* **build_paper.py** — PDF собирается из `REPORT.md`, поэтому текст правится в одном месте.

## Методика (кратко; подробно — REPORT.md, раздел 5)

* **Данные:** sklearn breast cancer (569 × 30, 62.7 % benign). Для каждого seed:
  стратифицированный split 80/20 → StandardScaler → PCA до n компонент → MinMax в [0, π].
  Все преобразования обучаются **только на train** (проверяется автоматически).
* **QNN:** RY(xᵢ); L слоёв [RY(θ), RZ(θ) + кольцо CNOT (+ шум)]; p = (1 + ⟨Z₀⟩)/2; n·L·2 параметров.
* **MLP:** n → 4 tanh → 1 sigmoid; при n = 4 это 25 параметров (QNN 4 × 3: 24).
* **Обучение (одинаково):** BCE, Adam (lr 0.05), 30 эпох, batch 32, seed 0–4 (seed задаёт
  split, инициализацию и порядок батчей → сравнения парные).
* **Шум:** `default.mixed`, `DepolarizingChannel(p)` на каждом кубите после каждого слоя.
  p — параметр математической модели, **не** частота ошибок реального процессора.

### Что сделать идентичным для QNN и MLP было невозможно
* Инициализация: QNN θ ~ U[0, 2π) (углы периодичны), MLP — Xavier.
* Выход: у MLP есть bias и свободный масштаб логита; у QNN (1+⟨Z⟩)/2 без обучаемого масштаба.
* Деполяризующий шум есть только у QNN; поэтому обе модели дополнительно проверены
  одинаковым шумом во **входных данных** (`robustness`).
* Время QNN — время *симуляции* на CPU, а не работы квантового устройства.

## Воспроизводимость

* Окружение: Windows 11 Pro 10.0.26200, AMD Ryzen 5 5600H (6 ядер / 12 потоков), Python 3.14.0,
  PennyLane 0.45.1, NumPy 2.5.5, SciPy 1.18.1, autograd 1.8.0, scikit-learn 1.9.1, pandas 3.1.1,
  matplotlib 3.11.2. Полный снимок: `results/environment.json`.
* Seed: 0, 1, 2, 3, 4. Один BLAS-поток на процесс.
* Проверено: (1) повторное обучение с тем же seed даёт побитово тот же результат;
  (2) переобучение всех 35 моделей эксперимента C совпало со старыми с Δ = 0;
  (3) установка с нуля из `requirements.txt` в новое окружение воспроизвела все 50 обучений
  экспериментов A и B с Δ = 0.

## Известные проблемы и история запуска

* **Сон ноутбука.** Первый прогон эксперимента C (30.11.2026, 16:59–21:37) пришёлся на работу
  от батареи и Modern Standby: accuracy/loss не пострадали (вычисления детерминированы), но время
  обучения было неверным (до 16 466 с вместо ~130 с). Эксперимент перезапущен через `--rerun`;
  старые строки — в `results/superseded_runs.csv`, лог — `results/logs/log_noise.txt`.
  Для длинных запусков держите компьютер на зарядке и с открытой крышкой.
* **Шумные эксперименты только на 4 кубитах:** матрица плотности занимает 4ⁿ; один шаг обучения
  при n = 6 занимает ~6 с (≈ 45 мин на обучение), при n = 8 — не завершился за несколько минут.
