"""Testes anti-vazamento do harness de predição (avaliacao.py) sobre o log do gerador."""
import pytest

import avaliacao as av


@pytest.mark.parametrize("nome, ok, detalhe", av.testes_vazamento())
def test_vazamento(nome, ok, detalhe):
    assert ok, f"{nome}: {detalhe}"
