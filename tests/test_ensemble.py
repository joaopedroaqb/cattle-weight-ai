"""Aritmética da regra congelada. Não carrega redes nem lê dados de animais."""
import math
import unittest
from scripts.ensemble import combinar


class TesteEnsemble(unittest.TestCase):
    def test_exemplo_do_piloto(self):
        r = combinar(172.8, 172.2, 165.2)
        self.assertAlmostEqual(r.base, 172.62)
        self.assertAlmostEqual(r.peso, 171.2102)
        self.assertAlmostEqual(r.diferenca_tta, 0.6)
        self.assertAlmostEqual(r.diferenca_modelos, 7.42)

    def test_pesos_efetivos(self):
        self.assertAlmostEqual(combinar(1, 0, 0).peso, 0.567)
        self.assertAlmostEqual(combinar(0, 1, 0).peso, 0.243)
        self.assertAlmostEqual(combinar(0, 0, 1).peso, 0.190)

    def test_consenso(self):
        r = combinar(200, 200, 200)
        self.assertAlmostEqual(r.peso, 200)
        self.assertAlmostEqual(r.diferenca_modelos, 0)

    def test_valores_nao_finitos(self):
        for x in [math.nan, math.inf, -math.inf]:
            with self.subTest(x=x), self.assertRaises(ValueError):
                combinar(150, x, 140)


if __name__ == "__main__":
    unittest.main()
