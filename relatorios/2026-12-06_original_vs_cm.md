# Método original x método CM em pessoas nunca vistas

Experimento de 2026-12-06 e 2026-12-07, branch `testes`. Scripts e logs em
[experimentos/original_vs_cm/](../experimentos/original_vs_cm/).

## Pergunta

O método CM classifica primeiro a configuração de mão de cada frame (61 configurações, com um
classificador treinado no LIBRAS-HC-RGBDS-2011) e passa essa informação ao modelo de sinais. O
método original passa ao modelo os pontos das mãos, do corpo e do rosto direto do MediaPipe. A
pergunta é se o CM reconhece melhor os sinais de uma pessoa que não aparece no treino.

## Como foi medido

Os dois métodos usam o mesmo modelo de sinais (`ModeloSinais`: Conv1D, GRU bidirecional e camada
linear) e o mesmo cache de landmarks. Só as features de entrada mudam. Foram comparadas 4 variantes:

| Variante | Features por frame |
|---|---|
| original | pontos das mãos, do corpo e do rosto (`2_treinar.py`) |
| CM prob | as 61 probabilidades de configuração de cada mão, mais posição, orientação e rosto |
| CM emb | igual ao CM prob, com o vetor interno de 128 valores do classificador no lugar das probabilidades |
| CM + originais | CM prob somado às features do original |

Em cada rodada, algumas pessoas saem inteiras do treino e ficam só no teste. Dentro de uma rodada,
as 4 variantes usam a mesma divisão e as mesmas seeds. A métrica é o top-1 (e o top-5) nos vídeos
dessas pessoas.

Foram usados dois vocabulários:

1. **20 classes**, os 20 sinais do MINDS-Libras, com 50 vídeos por classe no treino. São 3 rodadas,
   que tiram as pessoas `minds_12`, `minds_01` e `minds_05`. Cada pessoa de teste tem 100 vídeos.
2. **65 classes**, os 20 sinais do MINDS mais 45 glosas de uma palavra do LIBRAS-EQT-UECE
   ([classes_ativas_65.txt](../classes_ativas_65.txt)). São 5 rodadas, uma para cada pessoa da
   EQT-UECE (validação cruzada nessa base). Cada rodada também tira uma pessoa do MINDS:

   | Rodada | r1 | r2 | r3 | r4 | r5 |
   |---|---|---|---|---|---|
   | Teste | `minds_12`, `eqt_5` | `minds_01`, `eqt_1` | `minds_05`, `eqt_3` | `minds_02`, `eqt_2` | `minds_06`, `eqt_4` |

   Ficam cerca de 2230 vídeos no treino e 375 a 382 no teste: 100 da pessoa do MINDS e 275 a 282 da
   pessoa da EQT. No treino ficam 11 pessoas do MINDS e só 4 da EQT-UECE.

O vocabulário de 65 foi montado depois que o de 20 saturou. MINDS e EQT-UECE são as únicas bases
com várias pessoas gravando o mesmo sinal. As outras têm de 1 a 7 vídeos por classe, poucos para
separar uma pessoa inteira para teste.

## Resultados

Top-1 médio na pessoa nunca vista (top-5 entre parênteses). O vocabulário de 20 tem 3 rodadas; o
de 65, 5.

| Variante | 20 classes | 65 classes, MINDS | 65 classes, EQT-UECE |
|---|---|---|---|
| original | 99,0% (100) | 98,8% (100) | 78,8% (96,3) |
| CM prob | 99,7% (100) | 95,4% (100) | **84,3%** (97,8) |
| CM emb | 98,0% (100) | 97,8% (99,6) | 76,6% (94,0) |
| CM + originais | 100% (100) | 98,8% (100) | 80,9% (97,2) |

Top-1 na pessoa da EQT-UECE, por rodada:

| Variante | r1 (`eqt_5`) | r2 (`eqt_1`) | r3 (`eqt_3`) | r4 (`eqt_2`) | r5 (`eqt_4`) |
|---|---|---|---|---|---|
| original | 73,1% | 68,5% | 78,6% | 90,6% | 83,0% |
| CM prob | 81,8% | 79,3% | 81,9% | 90,2% | 88,3% |
| CM emb | 73,8% | 72,5% | 75,7% | 78,6% | 82,6% |
| CM + originais | 79,3% | 74,6% | 76,1% | 87,3% | 87,2% |

O treino de cada variante levou de 2 a 3,6 minutos numa RTX 5060. A exceção foi o CM + originais,
que levou de 4 a 7 minutos.

## Leitura

Com 20 classes e 11 pessoas no treino, as 4 variantes ficam entre 98% e 100%. A diferença entre
elas é de 0 a 5 vídeos em 100, que está dentro do ruído, e esse vocabulário não separa os métodos.

Com 65 classes, a EQT-UECE separa os métodos. O CM prob ganhou do original em 4 das 5 pessoas
(+8,7, +10,8, +3,3 e +5,3 pontos) e empatou na quinta (-0,4). Em média, ganhou 5,5 pontos. No MINDS
ele perdeu 3,4 pontos em média, quase tudo em duas pessoas (`minds_02`, 92% contra 100%, e
`minds_06`, 96% contra 100%).

A explicação que proponho é que a configuração de mão vem de um classificador treinado com outras
6 pessoas. Com 4 pessoas no treino (EQT), o modelo de sinais não consegue aprender sozinho como a
mão varia entre pessoas, e a configuração já pronta ajuda. Com 11 pessoas (MINDS), o original já
aprende isso, e o CM perde detalhes da mão que os pontos crus têm.

A vantagem varia muito com a pessoa de teste. Nas duas pessoas em que o original já ia bem (`eqt_2`,
90,6%, e `eqt_4`, 83,0%), o ganho foi menor ou nenhum. Nas três mais difíceis para o original, o
ganho foi de 3 a 11 pontos.

Os maiores ganhos do CM prob, somando as 5 rodadas, foram em sinais que se distinguem pela forma
da mão:

- `anterior` subiu de 6 para 13 acertos em 30;
- `próxima`, de 15 para 22 em 30;
- `oscilar`, de 25 para 41 em 60.

No grupo `já`/`ainda`/`anterior`/`próxima`, o acerto foi de 73 para 93 em 120. Nos números
(`dez`/`quinze`/`trinta`), de 69 para 83 em 90.

Nenhuma variante resolveu `energia` (cerca de 16 em 30) nem `religar` (3 a 8 em 30), que se confunde
com `anterior`. `instável` costuma ser classificado como `ruim`.

O CM emb e o CM + originais ficaram abaixo do CM prob na EQT-UECE. Uma hipótese, não testada, é
que mais features com só 4 pessoas no treino facilitem ao modelo decorar as pessoas do treino.

## Limitações

- O conjunto de teste também escolhe o checkpoint, pelo early stopping na perda de teste. Isso
  deixa os números um pouco otimistas, para todas as variantes por igual. A correção é treinar um
  número fixo de épocas e avaliar o último modelo (`--epocas-fixas`, `rodar.sh 65 fixo`), adicionada
  em 2026-12-07 e ainda não rodada.
- No MINDS foram testadas 5 das 12 pessoas.
- Os vídeos do MINDS e da EQT-UECE são de estúdio, com câmera fixa. Nenhum modelo foi testado com
  webcam.

## Como reproduzir

Os passos de dados e de ambiente estão no [README](../README.md) (seções 2 a 4). Com o cache das 65
classes extraído:

```bash
bash experimentos/original_vs_cm/rodar.sh 65        # 20 treinos, cerca de 1 h
python experimentos/original_vs_cm/comparar.py 65   # tabelas e acerto por classe
```

Com 15 GB de RAM, rodar com `WORKERS=4` e dentro de uma unidade do systemd com teto de memória.
O comando está em [retomar_65.sh](../experimentos/original_vs_cm/retomar_65.sh).
