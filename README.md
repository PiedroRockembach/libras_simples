# Reconhecimento de sinais de Libras em tempo real

Reconhece sinais **dinâmicos** de Libras pela webcam a partir de landmarks do MediaPipe (mãos, corpo
e rosto). Há dois métodos, que usam o mesmo cache de landmarks:

| Método | Scripts | O que o modelo de sinais vê em cada frame |
|---|---|---|
| **Original** | `1_extrair.py`, `2_treinar.py`, `3_tempo_real.py` | os pontos das mãos, do corpo e do rosto |
| **CM** (configurações de mão) | `cm_1` a `cm_4` + `configuracoes.py` | a **configuração** de cada mão (uma das 61 do LIBRAS-HC), a posição e a orientação de cada mão e a posição do rosto |

Este README é o passo a passo para montar tudo numa máquina nova. O porquê das escolhas está no
[GUIA.md](GUIA.md), e as decisões e o estado do projeto estão no [CLAUDE.md](CLAUDE.md).

> **Branch `testes`:** usa só os **20 sinais do MINDS-Libras** ([classes_ativas.txt](classes_ativas.txt)).
> Para esses passos, a única base de sinais obrigatória é o MINDS-Libras (câmera Canon).

---

## 1. Ambiente

Testado no Linux (Debian 12, Python 3.11) e no Windows, com GPU NVIDIA. Sem GPU também funciona,
só que o treino fica mais lento.

```bash
git clone <repositório> libras_simples && cd libras_simples
git checkout testes
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

- **PyTorch com GPU:** o `pip install torch` padrão no Windows instala a versão **só CPU**. Com placa
  NVIDIA, veja a "CUDA Version" no `nvidia-smi` e instale a versão correspondente, por exemplo
  `pip install torch --index-url https://download.pytorch.org/whl/cu132`. Para conferir:
  `python -c "import torch; print(torch.cuda.is_available())"`.
- **MediaPipe:** usa a API Tasks (testado com o 1.2.3). Os modelos `.task` são baixados sozinhos para
  `modelos_mediapipe/` na primeira execução. Os avisos `INFO`/`WARNING` que ele imprime são normais.
- **Espaço em disco:** cerca de 60 GB livres para o download do MINDS. Depois de extrair, os zips podem
  ser apagados.

## 2. Dados

Nada de dados vai para o git (só os manifestos, em `dados/manifestos/`). Tudo fica em `dados/`.

### 2.1 MINDS-Libras (sinais; obrigatório)

20 sinais × 12 pessoas × 5 repetições (UFMG, CC-BY-4.0, Zenodo 2667329, 12 zips, ~55 GB).

```bash
python preparacao/baixar_videos.py --fontes minds_libras_rgb                         # só mostra o plano
python preparacao/baixar_videos.py --fontes minds_libras_rgb --executar --organizar  # baixa, extrai e organiza
```

- O download é retomado se cair, o MD5 de cada zip é conferido, e só os vídeos RGB da câmera Canon são
  extraídos. Por padrão, cada zip é apagado depois de extraído; `--manter-zips` mantém os zips.
- **Rode o `--organizar` com todos os zips já extraídos, de uma vez.** O organizador gera o
  manifesto, que traz a coluna `sinalizador` usada para separar o teste por pessoa, a partir do que
  está na pasta de extração naquele momento. Organizar em lotes deixaria o manifesto só com o último
  lote.
- Resultado esperado: `dados/videos/<sinal>/minds_libras_rgb__s<NN>_<sinal>_r<n>.mp4`, com 1158
  vídeos em 20 pastas.
- Zips de mais de 4 GB desse pacote foram criados sem ZIP64. O script já trata isso
  (`corrigir_offset_zip`). Um "Bad magic number" significa uma versão antiga do script.

Outras bases (Incluir Tecnologia, V-LIBRASIL, MINDS Kinect e o catálogo MALTA) são usadas na branch
principal. Para baixá-las, rode `python preparacao/baixar_videos.py`; os detalhes estão no CLAUDE.md.

### 2.2 LIBRAS-HC-RGBDS-2011 (configurações de mão; só para o método CM)

61 configurações de mão × 6 pessoas × 2 tomadas, gravadas com Kinect (VRI/UFPR, cerca de 9 GB).
[Página do dataset](https://web.inf.ufpr.br/vri/databases/brazilian-sign-language-libras-hand-configurations-database/).
O uso é **não comercial**, citando: A. J. Porfirio, K. L. Wiggers, L. E. S. Oliveira, D. Weingaertner,
*LIBRAS Sign Language Hand Configuration Recognition Based on 3D Meshes*, IEEE SMC 2013,
[DOI 10.1109/SMC.2013.274](https://doi.org/10.1109/SMC.2013.274).

```bash
mkdir -p dados/brutos
curl -L -o dados/brutos/LIBRAS-HC-RGBDS-2011.tar http://www.inf.ufpr.br/vri/databases/LIBRAS-HC-RGBDS-2011.tar
tar -xf dados/brutos/LIBRAS-HC-RGBDS-2011.tar -C dados/brutos/
ls dados/brutos/LIBRAS-HC-RGBDS-2011/      # C1_1.tar.gz ... C6_2.tar.gz (12 arquivos)
```

Se o `tar` criar a pasta com outro nome, renomeie para `dados/brutos/LIBRAS-HC-RGBDS-2011/`. Os
`C*.tar.gz` **não** precisam ser extraídos, porque os scripts leem direto deles. Depois de conferir,
o `.tar` original pode ser apagado.

- Os vídeos são `.oni` (OpenNI), mas os scripts tiram a imagem colorida sem precisar do OpenNI.
- Numeração: no arquivo `C<pessoa>_<tomada>_<Z>`, Z vai de 0 a 60 e corresponde à **figura Z+1** da
  tabela de Pimenta e Quadros (Fig. 1.1 da
  [dissertação de Porfirio, 2013](http://www.inf.ufpr.br/vri/alumni/2013-AndresPorfirio/pos-defesa-2013-03-26.pdf)).
  Os scripts mostram `CM <Z+1>`.
- 5 vídeos do pacote estão vazios (`C1_1_6`, `_35`, `_42`, `C3_1_3`, `C4_2_33`) e são pulados.

Para ver os vídeos (gera mp4 e mosaicos em `dados/brutos/LIBRAS-HC-RGBDS-2011/visualizar/`):

```bash
python preparacao/libras_hc_visualizar.py --arquivos C1_1 --mosaico   # 1 imagem com as 61 configurações
python preparacao/libras_hc_visualizar.py --arquivos C1_1 --configs 2  # vídeo mp4
```

### 2.3 LIBRAS-EQT-UECE (opcional; vocabulário de comparação de 65 classes)

178 glosas de atendimento de companhia de energia, 5 informantes, cerca de 30 vídeos por glosa
(1080p, CC BY-NC 4.0, citar a publicação). O adaptador lê a pasta extraída do pacote RGB e cria
links em `dados/videos/` (só as 46 glosas de uma palavra, que viram 45 classes; `--com-frases`
traz também as frases). O caminho padrão está em `ORIGEM`, no adaptador; use `--origem` se for outro.

```bash
python preparacao/eqt_uece_pre_tratamento.py --executar
python 1_extrair.py --classes classes_ativas_65.txt --processos 6   # 20 do MINDS + 45 da EQT
```

## 3. Método original

```bash
python 1_extrair.py                   # MediaPipe em cada vídeo -> dados/landmarks/ (cache; ~9 min/970 vídeos)
python 2_treinar.py                   # -> modelo_sinais.pt (~2-3 min na GPU)
python 3_tempo_real.py --modelo modelo_sinais.pt
```

- O `1_extrair.py` pula o que já está no cache e refaz só os arquivos de versão antiga.
- O `2_treinar.py` usa, por padrão, exatamente 50 vídeos por classe no treino e manda o resto para o
  teste, com a pessoa `minds_12` inteira fora do treino. O relatório final mostra o top-1 e o top-5
  por grupo; o número que importa é o **"pessoas novas"**.
- Por padrão o checkpoint é a época com a menor perda no teste (early stopping), o que deixa o
  número um pouco otimista. Para uma medida honesta, `--epocas-fixas` treina todas as `--epocas` e
  avalia o último modelo (vale também para o `cm_3_treinar_sinais.py`).
- No `3_tempo_real.py`, `q` sai e `c` limpa a frase. Capture a câmera em 640×480 para ter um fps bom.
- Acompanhamento: os treinos (`2_treinar.py`, `cm_2`, `cm_3`) imprimem uma linha por época com
  barra, métricas, ★ quando o checkpoint melhora, contagem do early stopping e tempo restante, e
  gravam o mesmo em `~/.cache/claude-progress/libras-treino-<nome>.json`.
- Memória: cada processo do `1_extrair.py` usa ~950 MB e cada worker do treino carrega o PyTorch.
  Com 15 GB de RAM, use `--processos 6` na extração e no máximo 2 treinos de 4 workers ao mesmo tempo.

## 4. Método CM (configurações de mão)

Precisa do cache do passo 3 (`dados/landmarks/`) e do LIBRAS-HC (2.2).

```bash
python cm_1_extrair_hc.py                              # mãos do LIBRAS-HC -> dados/landmarks_hc/ (~4 min)
python cm_2_treinar_configuracoes.py                   # mede o classificador (pessoa 6 fora do treino)
python cm_2_treinar_configuracoes.py --pessoas-teste   # modelo final, com as 6 pessoas -> modelo_configuracoes.pt
python cm_3_treinar_sinais.py                          # -> modelo_sinais_cm.pt
python cm_4_tempo_real.py --modelo modelo_sinais_cm.pt
```

- `cm_2`: treina o classificador das 61 configurações (uma mão, um frame). Rode **primeiro sem**
  `--pessoas-teste` para ver a acurácia em alguém novo e **depois com** `--pessoas-teste` vazio para
  gerar o modelo usado nos passos seguintes.
- `cm_3`: mesmos argumentos do `2_treinar.py`, mais:
  - `--cm-repr emb`: usa o vetor interno de 128 valores do classificador em vez das 61 probabilidades;
  - `--com-originais`: acrescenta as features do método original.
- `cm_4`: o classificador de configurações vai dentro do `modelo_sinais_cm.pt`, e a tela mostra a
  configuração vista em cada mão. Para testar sem webcam:
  `--camera video.mp4 --sem-janela`.

## 5. Resultados

Comparação pareada em `experimentos/original_vs_cm/` (`rodar.sh [20|65] [fixo]`, depois `comparar.py [20|65] [fixo]`;
`fixo` = `--epocas-fixas`, logs com prefixo próprio):
3 rodadas (5 no vocabulário 65), cada uma com pessoas diferentes só no teste; mesma divisão e mesmas seeds em todas as
variantes. Top-1 médio na pessoa nunca vista (2026-12-06):

| Variante | 20 classes (MINDS) | 65 classes: MINDS | 65 classes: EQT-UECE |
|---|---|---|---|
| original | 99,0% | 98,8% | 78,8% |
| CM prob | 99,7% | 95,4% | **84,3%** |
| CM emb | 98,0% | 97,8% | 76,6% |
| CM + originais | 100% | 98,8% | 80,9% |

Com 20 classes e 10+ pessoas no treino, tudo satura. Com 65 (5 rodadas, uma por pessoa da EQT-UECE),
o CM prob ganha do original na EQT-UECE em 4 das 5 pessoas e empata na quinta, onde só há 4 pessoas
no treino, e perde 3,4 pontos no MINDS. Relatório: [relatorios/](relatorios/). O teste também escolhe o checkpoint, o que infla todas as variantes por igual; a medida sem isso
é `rodar.sh 65 fixo` (ainda não rodada).

## 6. Problemas conhecidos

- **"Bad magic number" ao extrair o MINDS:** versão antiga do `baixar_videos.py`. Atualize e rode
  de novo; zips já baixados não são baixados outra vez.
- **Manifesto do MINDS com menos de 1158 linhas:** a organização foi feita em lotes. Coloque todos os
  vídeos de volta em `dados/brutos/minds_libras_rgb/extracted/`, nos caminhos da coluna
  `arquivo_original` do manifesto versionado, e organize de novo de uma vez.
- **`3_tempo_real.py` recusa o modelo:** o modelo foi treinado com outro conjunto de features. Treine
  de novo. Modelos CM só abrem no `cm_4_tempo_real.py`, e vice-versa.
- **Webcam real:** os dois scripts de tempo real foram testados com vídeos no lugar da câmera; com
  webcam ainda não.
