[Início](../README.md) / Arquitetura

# Como duas vistas viram uma previsão em kg

A imagem lateral mostra o comprimento e a profundidade do tronco. A traseira acrescenta informação sobre a largura do animal. As duas vistas passam pelo mesmo extrator de características dentro de cada modelo.

## Entrada e representação

O pré-processamento completa a imagem com bordas pretas até formar um quadrado, redimensiona para 320 × 320 pixels e converte os canais em tensor. A normalização usa as médias RGB `(0.485, 0.456, 0.406)` e os desvios `(0.229, 0.224, 0.225)`.

| Componente | Dimensão | Significado |
|---|---:|---|
| `fs` | 768 | Características da lateral |
| `fr` | 768 | Características da traseira |
| `abs(fs − fr)` | 768 | Diferença por característica |
| `meta` | 5 | Sexo em três posições (F, M, U) e presença das duas vistas |
| **Concatenação** | **2.309** | Entrada da regressão |

Quando falta uma vista, o procedimento de referência passa uma imagem preta pelo extrator e ajusta o indicador de presença. Para a coleta do piloto, priorize o par completo.

A regressão usa camadas lineares de 2.309 → 512 → 128 → 1, com GELU e dropout de 0,25 e 0,15 entre elas. Na inferência, o modelo opera em modo de avaliação. Cada checkpoint usa os próprios valores de `y_mean` e `y_std` para recuperar a escala em kg antes da combinação.

## A regra em uso

Cada sigla descreve primeiro a lateral e depois a traseira. `O` representa a foto original e `F` o espelhamento horizontal. A variação de orientação durante a inferência é chamada de *test-time augmentation* (TTA).

| Previsão | Lateral | Traseira | Participação final |
|---|---|---|---:|
| A · OF | Original | Espelhada | 56,7% |
| A · FF | Espelhada | Espelhada | 24,3% |
| B · OO | Original | Original | 19,0% |

```python
base = 0.70 * a_of + 0.30 * a_ff
peso_kg = 0.81 * base + 0.19 * b_oo

diferenca_tta = abs(a_of - a_ff)
diferenca_modelos = abs(base - b_oo)
```

As duas diferenças também estão em kg. Se as orientações divergem, examine as fotos. Se os modelos divergem, confira também a presença das duas vistas e os checkpoints selecionados. Duas redes podem concordar e ainda assim errar. A estabilidade é um indicador empírico.

## Exemplo reproduzível

Com 172,8 kg, 172,2 kg e 165,2 kg nas entradas, a base resulta em 172,62 kg. A diferença entre orientações é de 0,60 kg e entre modelos é de 7,42 kg. O resultado antes do arredondamento é 171,2102 kg.

O [cálculo de referência](../scripts/ensemble.py) e os [testes](../tests/test_ensemble.py) isolam essa etapa para facilitar a comparação com o motor do aplicativo. A inferência completa requer os pesos e as imagens originais.

[Consultar a validação](validacao.md)
