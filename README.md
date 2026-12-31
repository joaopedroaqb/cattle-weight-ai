<img src="docs/capa.png" width="100%" alt="Cattle Weight AI — Visão computacional para pecuária. Vistas lateral e traseira de um bovino.">

<p align="center">
  <a href="#como-executar">Como executar</a> &nbsp; · &nbsp;
  <a href="docs/arquitetura.md">Arquitetura</a> &nbsp; · &nbsp;
  <a href="docs/validacao.md">Validação</a> &nbsp; · &nbsp;
  <a href="models/README.md">Modelos</a> &nbsp; · &nbsp;
  <a href="data/README.md">Dados locais</a>
</p>

# Estimativa de peso bovino por imagens

O **Cattle Weight AI** estima o peso vivo de um bovino a partir de duas fotos do mesmo animal, uma de lado e outra por trás. O aplicativo roda localmente e permite comparar a estimativa com a pesagem em balança durante um piloto de campo.

**Python 3.13** · **PyTorch** · **ConvNeXt-Tiny** · **Streamlit** · **Plotly**

| Erro médio absoluto | Animais na base | Animais na validação | Estágio |
|:---:|:---:|:---:|:---:|
| **22,35 kg** | **5.068** | **495** | Piloto local |

O erro acima vem de validação interna *out-of-fold* (OOF). É uma média entre animais. Para um bovino específico, o erro pode ser maior, sobretudo acima de 250 kg. A balança continua sendo a referência.

## Do pasto à estimativa

1. **Fotografe o animal.** Registre o corpo inteiro de lado e por trás, com os cascos visíveis. Use duas imagens da mesma sessão.
2. **Envie as fotos.** Em **Estimar peso**, selecione as vistas e informe o sexo. Use `U` se for desconhecido.
3. **Confira o resultado.** O painel exibe o peso em kg e a diferença entre as previsões. Uma diferença alta é um motivo para rever o enquadramento.
4. **Registre a pesagem.** Ao comparar o resultado com a balança, guarde também os casos em que houve erro grande.

### Um exemplo do piloto

| Estimativa | Balança | Erro absoluto |
|---:|---:|---:|
| 171,2 kg | 172,0 kg | 0,8 kg |

Este caso ilustra a leitura do painel. Para entender o desempenho no conjunto de animais, consulte os [resultados e limites da validação](docs/validacao.md).

## Como executar

No **CMD do Windows**, use Python 3.13, Git e Git LFS. Se você já tem a pasta organizada no computador, abra o CMD na raiz dela e comece pelo segundo bloco.

```bat
git lfs install
git clone https://github.com/joaopedroaqb/cattle-weight-ai.git
cd cattle-weight-ai
git lfs pull
```

Crie o ambiente virtual, instale as dependências do aplicativo e inicie o Streamlit.

```bat
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r app\requirements.txt
EXECUTAR.cmd
```

O inicializador confere os dois modelos e mostra o endereço local no terminal. Se o aplicativo pedir os arquivos, abra **Configuração** e indique os [caminhos dos modelos A e B](models/README.md). Para navegar pelas amostras históricas e consultar gráficos, configure também os [dados locais](data/README.md).

## Como a IA combina as fotos

Os dois modelos usam a mesma arquitetura ConvNeXt-Tiny, com pesos diferentes. O primeiro avalia duas orientações das fotos. O segundo avalia o par original. A estimativa final dá 81% de peso à primeira previsão combinada e 19% à segunda.

```mermaid
flowchart TD
    Fotos["Fotos lateral e traseira + sexo"] --> A["Modelo A · CV2"]
    Fotos --> B["Modelo B · CV2B com fotos originais (19%)"]
    A --> OF["Traseira espelhada (70%)"]
    A --> FF["Duas vistas espelhadas (30%)"]
    OF --> TTA["Média ponderada de A (81%)"]
    FF --> TTA
    TTA --> Final["Peso estimado em kg"]
    B --> Final
```

A [descrição da arquitetura](docs/arquitetura.md) detalha o pré-processamento, a fusão das vistas e o cálculo das discordâncias.

## Confira o cálculo sem instalar o aplicativo

Com Python 3.13, reproduza a combinação das três previsões arredondadas do exemplo. O primeiro comando deve retornar **171,21 kg**. O segundo verifica a regra de combinação com testes unitários.

```bat
py -3.13 -m scripts.ensemble 172.8 172.2 165.2
py -3.13 -m unittest discover -s tests -v
```

## Mapa do repositório

| Caminho | Conteúdo |
|---|---|
| [`app/`](app/) | Interface Streamlit, motor de inferência e configuração |
| [`models/`](models/) | Dois checkpoints via Git LFS e inventário de integridade |
| [`research/`](research/) | Scripts de experimentos e análises do projeto |
| [`scripts/`](scripts/) | Verificação dos arquivos e cálculo de referência |
| [`tests/`](tests/) | Testes da fórmula de inferência |
| [`docs/`](docs/) | Arquitetura, protocolo de avaliação e resultados |
| [`data/`](data/) | Instruções para conectar fotos e tabelas locais |

**Autoria** · [João Pedro Araujo Queiroz Barbosa](https://github.com/joaopedroaqb)
