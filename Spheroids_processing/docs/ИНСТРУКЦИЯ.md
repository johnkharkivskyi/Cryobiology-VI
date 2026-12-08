# Обробка Z-стеків сфероїдів

## Підготовка

1. Помістіть файли `zst_001.lsm` ... `zst_030.lsm` у `data/raw_data` або вкажіть іншу папку параметром `--raw-dir`.
2. Встановіть залежності в обраному Python-оточенні:

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Перевірте, які стеки буде знайдено, не запускаючи обробку:

   ```powershell
   python -m src.run_pipeline --start 1 --end 30 --dry-run
   ```

## Повний запуск

```powershell
python -m src.run_pipeline --start 1 --end 30
```

`--start` і `--end` — включні номери стеків у діапазоні `1..30`. За замовчуванням обробляються стеки `001..030`. Наприклад, `--start 4 --end 8` запускає стеки `004`, `005`, `006`, `007` і `008`.

Коефіцієнт заповнення сфероїда `P` налаштовується параметром `--packing` і передається як у `count_cells.py`, так і в `mc_cells.py`. За теорією типове значення — `1.0`; допустимий діапазон — `0 < P <= 1`. Наприклад:

```powershell
python -m src.run_pipeline --start 1 --end 30 --packing 0.85
```

Не змінюйте `P` без експериментального обґрунтування. Для запуску окремих модулів використовуйте той самий параметр і однакове значення: `python -m src.cell_count.count_cells ... --packing 0.85` та `python -m src.cell_count.mc_cells ... --packing 0.85`.

Для іншої папки з вихідними даними:

```powershell
python -m src.run_pipeline --start 1 --end 10 --raw-dir "D:\microscopy\raw_data"
```

На комп'ютері без сумісної CUDA можна примусово запустити InstanSeg на CPU:

```powershell
python -m src.run_pipeline --start 1 --end 30 --cell-device cpu
```

Щоб зупинитися після першої помилки, додайте `--stop-on-error`. Додаткову інтерактивну реконструкцію можна ввімкнути параметром `--with-3d`.

### Порядок виконання загального пайплайна

`src/run_pipeline.py` послідовно виконує такі етапи:

1. `file_prep.py` — один раз читає `.lsm` з кожної вихідної папки, зберігає канали для кожного Z-зрізу та розміри вокселя.
2. `src/preprocessing/get_masks.py` — створює маски сфероїда за зеленим каналом. Глобальна медіана ненульових пікселів обчислюється за гістограмою.
3. `src/cell_count/get_cell_size.py` — сегментує кожен зелений зріз; записує площі профілів у CSV і робастну оцінку площі у TXT.
4. `src/dead_zones/link_zones_lsm.py` — знаходить і з'єднує мертві зони в 3D та експортує бінарну маску кожного Z-зрізу.
5. `src/cell_count/count_cells.py` — інтегрує об'єм за масками сфероїда, віднімаючи лише перекриття з мертвими зонами, і оцінює кількість клітин за скоригованим об'ємом.
6. `src/cell_count/count_red.py` — рахує компоненти червоного сигналу всередині маски відповідного зрізу.
7. `src/cell_count/summarize_cells.py` — створює зведення розмірів виявлених 2D-профілів.
8. `src/cell_count/mc_cells.py` — оцінює розкид методом Монте-Карло, використовуючи скоригований об'єм із `analysis.csv`.
9. Якщо задано `--with-3d`, `src/3d_reconstruction/3D_reconstruct.py` відкриває інтерактивну візуалізацію.

Для моделі мертвих зон типовий шлях до ваг: `data/models_only_dead_zones_v10/final_base_v1/model_weights_best.pth`. Якщо файл лежить в іншому місці, передайте його через `--deadzone-weights "шлях\до\model_weights_best.pth"`. Маски зберігаються в `data/results/deadzones/zst_<id>/masks/`. Стовпець `Volume` у `data/results/<id>_analysis.csv` та об'єм у зведенні вже скориговані; додаткові стовпці показують початкову площу/об'єм і внесок мертвих зон. Усі об'єми обчислюються в мкм³ за розмірами вокселя з LSM-метаданих.

Для кожного стека створюється лог `data/results/<id>_pipeline.log`. Файл `data/results/<id>_mc_summary.txt` окремо зберігає вивід Монте-Карло, який також є в логу.

## Окремий запуск модулів

Запускайте команди з кореневої папки проєкту й указуйте однаковий ID стека для всіх етапів.

### 1. Підготовка `.lsm`

```powershell
python -m src.preprocessing.file_prep --raw_dir data/raw_data --processed_dir data/processed_data
```

Створюються папки `data/processed_data/green`, `data/processed_data/red`, `data/processed_data/combined` і файл `data/processed_data/voxel_size_zst_<id>.txt`. Скрипт обробляє всі `.lsm` у вказаній папці, а не лише один стек.

### 2. Маски сфероїда

```powershell
python -m src.preprocessing.get_masks --img_dir data/processed_data/green --output_dir data/processed_data/masks --id 001
```

Цей етап потрібен перед обчисленням об'єму та підрахунком червоних об'єктів.

### 3. Сегментація клітинних профілів

```powershell
python -m src.cell_count.get_cell_size --id 001 --dir data/processed_data/green --meta_dir data/processed_data --out_dir data/results
```

Результати: `data/results/cell_areas_zst_<id>.csv` і `data/results/cell_size_zst_<id>.txt`. Не запускайте повторну сегментацію того самого стека: модуль `cell_area_stats.py` тепер лише аналізує готовий CSV.

### 4. Мертві зони

```powershell
python -m src.dead_zones.link_zones_lsm --files zst_001 --lsm data/raw_data --out data/results/deadzones
```

Для моделі потрібні ваги `data/models_only_dead_zones_v10/final_base_v1/model_weights_best.pth`; інший шлях можна передати через `--weights`. Маски зберігаються в `data/results/deadzones/zst_001/masks/`.

### 5. Об'єм та оцінка кількості клітин

```powershell
python -m src.cell_count.count_cells --id 001 --dir data/processed_data/masks --meta_dir data/processed_data --output data/results --deadzone-masks data/results/deadzones/zst_001/masks
```

За потреби передайте коефіцієнт заповнення як `--packing 1.0` (типове значення, як у теоретичній моделі). Для узгодження з оцінкою Монте-Карло використовуйте однакове значення в обох модулях.

Результати: `data/results/<id>_analysis.csv` із даними за зрізами та `data/results/<id>_summary.txt` зі зведенням.

### 6. Червоні об'єкти

```powershell
python -m src.cell_count.count_red --id 001 --red_dir data/processed_data/red --masks_dir data/processed_data/masks --out_dir data/results
```

Для кожного червоного зрізу використовується відповідна маска з тим самим номером Z. Підрахунок виконується за 2D-компонентами; один об'єкт, видимий на кількох зрізах, може бути врахований повторно. Результат автоматично не віднімається від загальної оцінки кількості клітин.

### 7. Зведення профілів і діагностика розподілу

```powershell
python -m src.cell_count.summarize_cells --id 001 --areas data/results/cell_areas_zst_001.csv --output data/results
python -m src.cell_count.cell_area_stats --from-csv data/results/cell_areas_zst_001.csv
```

Перший модуль зберігає коротке зведення. Другий формує додатковий діагностичний звіт за наявними площами й не запускає InstanSeg.

### 8. Окремий запуск Монте-Карло

```powershell
python -m src.cell_count.mc_cells --analysis data/results/001_analysis.csv --areas data/results/cell_areas_zst_001.csv --packing 1.0
```

### 9. Окрема 3D-візуалізація

```powershell
python src/3d_reconstruction/3D_reconstruct.py --dir data/processed_data --masks_dir data/processed_data/masks --nuclei_masks_dir data/results/nuclei_masks_2d --id 001
```

Додайте `--reconstruct`, щоб віддзеркалити виміряну нижню половину для візуалізації, і `--nuclei`, щоб показати маски червоного каналу. Симетричне добудовування використовується лише для візуалізації й не змінює об'єм, який використовує `count_cells.py`.

## Призначення модулів

| Модуль | Призначення |
|---|---|
| `src/run_pipeline.py` | Оркестратор: діапазон стеків, порядок запуску, логи та обробка помилок. |
| `src/preprocessing/file_prep.py` | Читання LSM, експорт каналів і розмірів вокселя. |
| `src/preprocessing/get_masks.py` | Створення масок сфероїда із зелених зрізів. |
| `src/cell_count/` | Профілі клітин, об'єм, оцінка кількості й статистичні підсумки. |
| `src/dead_zones/` | Сегментація мертвих зон, з'єднання між зрізами та збереження масок. |
| `src/3d_reconstruction/` | Необов'язкова 3D-реконструкція для візуальної перевірки. |
| `src/run_pipeline.py` | Оркестратор: діапазон стеків, порядок запуску, логи та обробка помилок. |

## Обмеження інтерпретації

- У `count_cells.py` спостережуваний CV діаметрів 2D-профілів подається лише як описова статистика й більше не використовується як CV діаметрів 3D-клітин. Для моделі доступний параметр `--cell-cv-3d`; типове значення `0` означає явне припущення про однаковий розмір клітин, а не виміряний розкид.
- Середній 3D-діаметр обчислюється як наближення для монодисперсних сфер. Повну інверсію розподілу Wicksell/Saltykov не реалізовано: для неї потрібно вибрати й перевірити метод регуляризації/бінування на придатних даних.
- Типове значення коефіцієнта заповнення `P` залишається `1.0`. Для біологічних зразків це припущення потрібно перевірити; не задавайте інше `P` без обґрунтування.
- Червоні компоненти рахуються окремо на зрізах, не об'єднуються в 3D-об'єкти й не визначають об'єм некротичної зони. Тому вони не віднімаються від загальної кількості клітин і не дорівнюють автоматично кількості унікальних загиблих клітин.
- Порядок каналів LSM зараз заданий у `file_prep.py` індексами каналів. Перевірте відповідність каналів конкретному протоколу знімання; автоматичний розбір ScanInformation не додано без перевірки структури метаданих вихідних файлів.
- `file_prep.py` поки завантажує серію LSM повністю в RAM. Потокове читання не ввімкнено: перед його впровадженням потрібно перевірити структуру сторінок та осей Z/C у файлах, інакше можна переплутати канали або координати.
- Інтерполяція Z у 3D-візуалізації не використовується: фізичний крок задається безпосередньо в сітці. Зрізи зберігаються у правильній послідовності, зокрема й порожні, щоб не зміщувати координати Z.
- InstanSeg виконує inference у режимі `torch.no_grad()` усередині власної реалізації. Сегментується весь стек: вибір лише кількох центральних зрізів не ввімкнено, оскільки репрезентативність такої вибірки не підтверджено.
