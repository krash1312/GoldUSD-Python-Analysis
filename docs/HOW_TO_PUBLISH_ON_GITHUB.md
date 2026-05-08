# Как выложить проект на GitHub

1. Создайте новый репозиторий на GitHub.
2. Распакуйте архив `GoldUSD_GitHub_Ready.zip`.
3. Откройте терминал в папке `GoldUSD_GitHub_Ready`.
4. Выполните команды:

```bash
git init
git add .
git commit -m "Initial GoldUSD analysis project"
git branch -M main
git remote add origin <URL-вашего-репозитория>
git push -u origin main
```

После этого GitHub покажет `README.md`, графики и ноутбук.

Рекомендация: не добавляйте в корень лишние огромные файлы. Все результаты уже аккуратно разложены по папкам.
