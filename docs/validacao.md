[Início](../README.md) / Validação

# O que o erro médio de 22,35 kg mede

O erro absoluto médio (MAE) é a média das distâncias, em kg, entre a previsão e o peso de balança. Uma superestimativa de 20 kg conta tanto quanto uma subestimativa de 20 kg. A referência interna do projeto é **22,352887 kg**.

## População e divisão

A base de referência é a **BMGF-LivestockWeight-CV**, identificada na distribuição da acmeai.tech. O inventário do projeto registra 5.068 animais, dos quais 5.056 têm as duas vistas. A unidade de divisão é o animal.

| Conjunto | Animais | Uso |
|---|---:|---|
| Treino | 4.038 | Ajuste original dos modelos |
| Validação | 495 | Comparação das regras de inferência |
| Teste | 535 | Conjunto reservado com exposição parcial de rótulos |

Pelo menos um peso do conjunto de teste foi consultado durante o piloto. Para uma avaliação cega futura, identifique e exclua os casos já consultados ou colete uma nova amostra independente.

## Resultados registrados

Os valores vêm do registro técnico de setembro de 2026. A verificação dos arquivos locais confere sua integridade. Reproduzir as métricas exige as predições e os rótulos originais.

| Estratégia | MAE em kg | Interpretação |
|---|---:|---|
| CV2 original | 22,567688 | Referência inicial |
| Quatro orientações com pesos iguais | 22,454643 | Análise de orientação |
| CV2 com OF e FF em 70/30 | 22,420768 | Base do modelo A |
| **Dois modelos, ajuste por dobras (OOF)** | **22,352887** | Referência interna para comunicar o resultado |
| Dois modelos, 81/19 na validação completa | 22,326508 | Resultado exploratório |

**Como interpretar a diferença.** A comparação com o CV2 inicial indica redução de aproximadamente 0,215 kg. No ajuste por dobras, a mistura é avaliada em animais fora da dobra usada para escolher os pesos daquela rodada. Os 495 animais participaram de várias decisões ao longo do desenvolvimento. O resultado OOF ainda depende dessa base interna.

Na análise exploratória da regra fixa, a redução de MAE frente ao modelo A com TTA foi de 0,094 kg. O intervalo de 95% obtido por reamostragem foi de −0,068 a +0,257 kg. Como inclui zero, a vantagem do segundo modelo merece confirmação em novos animais.

## Limites em campo

- O conjunto de treino tem poucos animais nos extremos. O erro merece atenção especial acima de 250 kg, com tendência de subestimar os animais pesados.
- Raça, distância da câmera, postura, iluminação e oclusões podem mudar o resultado.
- A diferença entre previsões mede estabilidade. Ela não fornece uma probabilidade de acerto.
- O caso de 171,2 kg frente a 172,0 kg na balança é um exemplo individual.

## Próxima avaliação

Mantenha os dois checkpoints e a regra de combinação fixos. Registre a previsão antes de consultar a balança. Guarde o identificador pseudonimizado do animal, a data, os dois resultados e as condições de captura. Apure MAE, viés e tamanho da amostra por faixa de peso. Separe fotos repetidas do mesmo animal de novas observações independentes.

[Ver a arquitetura](arquitetura.md)
