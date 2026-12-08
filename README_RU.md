# SPORTS INTELLIGENCE AI — Android + облачный сервер

Проект содержит текущую Python/Streamlit-аналитику и Android WebView-оболочку. Поддерживаемые разделы: футбол, баскетбол, хоккей, теннис и настольный теннис.

## Быстрый запуск локально

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Создай `.streamlit/secrets.toml` на основе `.streamlit/secrets.toml.example`, добавь только свои действующие API-ключи и запусти:

```bash
python -m streamlit run app.py
```

## Облачное размещение

Подробная инструкция: [DEPLOY_HOSTING_RU.md](DEPLOY_HOSTING_RU.md). Для первого запуска рекомендован Streamlit Community Cloud. Учти, что бесплатный тариф может засыпать при бездействии и не обеспечивает гарантированную фоновую синхронизацию.

## Android APK

APK открывает опубликованную HTTPS-версию приложения. После публикации замени `https://YOUR-SECURE-APP-URL` в `android/app/src/main/java/com/sportsintelligenceai/app/MainActivity.kt` на адрес приложения и собери APK в Android Studio.

**Безопасность:** API-ключи хранятся только в секретах хостинга. Не помещай их в APK или GitHub.

## Точность прогнозов

Вероятности не являются гарантией результата. Если нет достаточной истории или надёжного источника, приложение должно явно показывать ограниченность данных. Результаты прогнозов следует сохранять и проверять на отложенной выборке.
