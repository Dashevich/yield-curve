# yield-curve

Восстановление кривой бескупонных ставок по ОФЗ-ПД (Мосбиржа, 2024-01 — 2026-10) и сравнение методов,
в том числе в стрессовых рыночных режимах.

Методы: бутстрэп (2 варианта), Нельсон–Сигель, Свенссон, NS с фиксированным τ, NS с якорем на RUONIA,
сглаживающий сплайн форвардов (VRP); эталон — КБД Мосбиржи.

Проверки: ошибка в выборке и вне её (leave-one-out на каждом дне, с доверительными интервалами),
длинный конец, нехватка выпусков (случайная и сценарии «как в стресс»), шум цен в пределах спреда,
модельный риск в рублях, дни заседаний ЦБ, главные компоненты, форварды как прогноз (тест Диболда–Мариано).
Рыночные режимы (спокойно / обычно / стресс) — по волатильности 10-летней ставки КБД и просадке RGBI.

«Точный взгляд» на ключевые дни: прогноз решения ЦБ к каждому заседанию, кривые каждые 30 минут
(10-минутные свечи) в дни заседаний, 30 самых стрессовых и 30 спокойных дней, настоящий спред бид/аск
(котировки на закрытие из файлов КБД).

## Запуск

```
pip install numpy pandas scipy matplotlib reportlab
python download_data.py            # ~25 мин; если https до биржи не проходит: ISS_BASE=http://iss.moex.com/iss/ python download_data.py
python run_analysis.py --tune      # (по желанию) подбор τ и штрафа сплайна
python run_analysis.py             # ~50 мин на 6 ядрах -> results/*.csv
python report.py                   # results/summary.md, results/numbers.json, results/fig_*.png
python events.py                   # заседания ЦБ и настоящий спред -> results/events.json
python download_intraday.py        # ~25 мин; 10-минутные свечи по выбранным дням (тоже через ISS_BASE)
python intraday.py                 # ~1 мин; внутридневные кривые -> results/intraday.json
python next_day.py --loo           # ~30 мин; перенос кривой на следующий день и риск-метрики -> results/next_day.json
python download_rusfar.py          # ставки RUSFAR (денежный рынок) -> data/raw/rusfar.csv
python plans.py                    # ~15 мин; купон/ликвидность, RUSFAR, шум с реальным спредом -> results/plans.json
python coupon_joint.py --tune      # ~5 мин; выбор формы эффекта купона и штрафа на 2024 H1
python coupon_joint.py             # ~15 мин; NS + купонный фактор, оценка вместе с кривой -> results/coupon_joint.json
python download_ruonia_fut.py      # фьючерсы на RUONIA (ликвидность) -> data/raw/ruonia_fut.csv, results/ruonia_fut.json
python block_sens.py                # чувствительность к длине блока бутстрэпа -> results/block_sens.json
python docs/build_report_tex.py     # docs/Итоговый_отчет.tex
python docs/build_slides_tex.py     # docs/Презентация.tex + Текст_доклада.md (текст к слайдам, роли)
python docs/build_explainer_tex.py  # docs/Объяснение_проекта.tex (объяснение, гиперпараметры, вопросы)
tectonic -X compile docs/<файл>.tex # PDF (или xelatex/pdflatex)
python docs/build_report.py         # архив прошлого этапа: docs/Предварительный_отчет.pdf
```

Итоговые таблицы — `results/summary.md`, итоговый отчёт — `docs/Итоговый_отчет.pdf`, объяснение и подготовка к защите — `docs/Объяснение_проекта.pdf`.
