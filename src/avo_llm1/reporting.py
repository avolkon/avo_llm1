"""Форматирование таблиц и подписей для печати в ноутбуке."""

from __future__ import annotations

def cards_plural(n: int) -> str:
    """Склонение «карточка» для целого числа n."""
    n_abs = abs(int(n)) % 100
    n1 = n_abs % 10
    if 11 <= n_abs <= 19:
        return "карточек"
    if n1 == 1:
        return "карточка"
    if 2 <= n1 <= 4:
        return "карточки"
    return "карточек"


def format_cards(n: int) -> str:
    """Строка «N карточка/карточки/карточек»."""
    return f"{n} {cards_plural(n)}"