[Início](../README.md) / Modelos

# Dois arquivos com o mesmo nome

Cada linha abaixo representa um conjunto distinto de pesos. Mantenha os diretórios separados. No menu **Configuração**, selecione os arquivos correspondentes, usando o caminho completo da sua cópia se necessário.

| Campo | Caminho a partir da raiz | Vistas |
|---|---|---|
| Modelo A | `models/cv2/cattle_weight_cv2_best.pt` | OF e FF |
| Modelo B | `models/cv2b/cattle_weight_cv2_best.pt` | OO |

O arquivo `checkpoints.json` contém o tamanho e o SHA-256 de cada arquivo importado. O verificador detecta alterações em relação a esse inventário e pesos idênticos. A verificação não comprova a origem nem a precisão de um modelo. Use somente checkpoints de procedência conhecida.

```bat
git lfs pull
git lfs ls-files
py -3.13 scripts\verificar.py
```

Se o terminal indicar que há apenas um ponteiro, verifique o acesso ao repositório e ao armazenamento Git LFS. Só prossiga com os dois arquivos completos.

A regra de inferência usa a arquitetura `convnext_tiny_two_view_shared`, entrada de 320 px e regressão com 2.309 características. Consulte os [detalhes técnicos](../docs/arquitetura.md).
