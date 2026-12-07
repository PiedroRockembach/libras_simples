# Como o reconhecedor de sinais de Libras foi montado

Estado em 2026-12-07, branch `testes`. Este documento explica cada etapa do projeto, as decisões
tomadas e a teoria de aprendizado de máquina por trás de cada uma. Os números citados vêm dos
logs do próprio projeto. Para rodar, o passo a passo está no [README](../README.md); as decisões
em forma curta estão no [CLAUDE.md](../CLAUDE.md); o experimento de comparação está em
[2026-12-06_original_vs_cm.md](2026-12-06_original_vs_cm.md).

## Sumário

1. [O problema](#1-o-problema)
2. [Visão geral do pipeline](#2-visão-geral-do-pipeline)
3. [Dados](#3-dados)
4. [Extração de landmarks com o MediaPipe](#4-extração-de-landmarks-com-o-mediapipe)
5. [Limpeza da sequência](#5-limpeza-da-sequência)
6. [Features do método original](#6-features-do-método-original)
7. [O tempo: reamostragem e velocidade](#7-o-tempo-reamostragem-e-velocidade)
8. [O modelo de sinais](#8-o-modelo-de-sinais)
9. [Treino](#9-treino)
10. [Método CM: configurações de mão](#10-método-cm-configurações-de-mão)
11. [Tempo real](#11-tempo-real)
12. [Avaliação e resultados](#12-avaliação-e-resultados)
13. [O que ainda não está pronto](#13-o-que-ainda-não-está-pronto)

---

## 1. O problema

O objetivo é reconhecer sinais **isolados e dinâmicos** de Libras: dado um trecho de vídeo com uma
pessoa fazendo um sinal, dizer qual sinal é. "Dinâmico" quer dizer que o sinal se define pelo
movimento ao longo do tempo, além da forma da mão num instante. Dois sinais podem ter a mesma
configuração de mão e diferir só pelo trajeto, ou pela ordem em que as coisas acontecem.

Em aprendizado de máquina, isso é **classificação de séries temporais multivariadas**. A entrada é
uma sequência de vetores (um por frame) e a saída é uma classe entre K possíveis. A tarefa tem o
nome de ISLR (*isolated sign language recognition*) na literatura. A tarefa vizinha, reconhecer
frases inteiras sem saber onde cada sinal começa, é o reconhecimento contínuo, que este projeto
ainda não faz.

A restrição que guia quase todas as decisões é a **falta de dados por classe**. Das 1069 classes
da base Incluir Tecnologia, 965 têm um único vídeo. Mesmo nas bases maiores, poucas pessoas
diferentes gravaram cada sinal. O risco central é o modelo decorar os vídeos de treino e falhar
com quem está na frente da câmera, que nunca apareceu no treino. Por isso a métrica que importa
em todo o projeto é o acerto numa **pessoa nunca vista**.

## 2. Visão geral do pipeline

```
Bases de vídeo (cada uma no seu formato)
   │  preparacao/<fonte>_pre_tratamento.py + base_unificada.py
   ▼
dados/videos/<classe>/<fonte>__<id>.mp4            pasta única de classes
   │  1_extrair.py: MediaPipe (mãos, pose, rosto) frame a frame
   ▼
dados/landmarks/<classe>/<fonte>__<id>.npz         cache de pontos brutos
   │
   ├── Método original: 2_treinar.py
   │     limpeza → augmentation → 344 features/frame → 32 passos + velocidade → ModeloSinais
   │     → modelo_sinais.pt → 3_tempo_real.py
   │
   └── Método CM: cm_1 … cm_4
         LIBRAS-HC → classificador de 61 configurações de mão (cm_2)
         limpeza → configuração de cada mão em cada frame → 166 features/frame → ModeloSinais
         → modelo_sinais_cm.pt → cm_4_tempo_real.py
```

Todo o pré-processamento que o treino e a câmera precisam fazer igual fica em `comum.py` (e, no
método CM, em `configuracoes.py`). O motivo é o *training-serving skew*: se a câmera normalizar os
pontos de um jeito minimamente diferente do treino, o modelo recebe uma distribuição de entrada
que nunca viu e erra, mesmo com um bom acerto no teste. Ter uma única função para os dois lados
elimina essa classe de erro.

---

## 3. Dados

### 3.1 Bases usadas

| Base | O que tem | Pessoas por sinal | Uso atual |
|---|---|---|---|
| Incluir Tecnologia (YouTube) | 1069 classes, 1187 vídeos | 1 | branch principal; 18 vídeos entram no vocabulário de 65 |
| MINDS-Libras (UFMG) | 20 sinais × 12 pessoas × 5 repetições | 12 | núcleo dos vocabulários de 20 e de 65 |
| V-LIBRASIL (UFPE, via Kaggle) | 1364 palavras × 3 pessoas | 3 | branch principal; 48 vídeos entram no vocabulário de 65 |
| LIBRAS-EQT-UECE (UECE) | 178 glosas × 5 pessoas × ~6 repetições | 5 | 45 classes no vocabulário de 65 |
| LIBRAS-HC-RGBDS-2011 (UFPR) | 61 configurações de mão × 6 pessoas × 2 tomadas | 6 | só o classificador de configurações do método CM |

O vocabulário atual de trabalho tem **65 classes** e 2609 vídeos: os 20 sinais do MINDS e 45 glosas
de uma palavra da EQT-UECE. Essas duas são as únicas bases com várias pessoas fazendo o mesmo
sinal, o que permite separar uma pessoa inteira para teste.

### 3.2 Pasta única de classes

Todas as bases são convertidas para o mesmo formato: `dados/videos/<classe>/<fonte>__<id>.mp4`. A
classe é o nome da pasta, então o rótulo vai junto com o arquivo e não depende de planilha. Se
duas bases têm o mesmo sinal, os vídeos caem na mesma pasta e viram exemplos da mesma classe. Isso
é o que permite somar bases.

A conversão segue o padrão de projeto **adaptador**:

- `preparacao/base_unificada.py` é o núcleo comum. Normaliza os rótulos, move ou cria links para
  os arquivos, escreve os manifestos, confere o sha256 de cada vídeo e avisa sobre possíveis
  duplicatas entre bases (`guarda roupa` x `guarda-roupa`). É idempotente (rodar duas vezes não
  muda nada) e, por padrão, só mostra o plano (*dry run*).
- `preparacao/<fonte>_pre_tratamento.py` é um adaptador por base, que só sabe ler o formato dela
  e devolve uma lista de itens.

O prefixo `<fonte>__` no nome do arquivo evita colisão entre bases e mantém a origem de cada vídeo
rastreável até o cache de landmarks.

### 3.3 Regras de rótulo

Um rótulo errado ensina o modelo a errar. Se "Bom dia" e "bom dia" fossem classes diferentes, o
modelo seria punido por acertar o sinal. As regras ficam em `normalizar_rotulo()` e na lista
`UNIR`:

- tudo em minúsculas;
- grafias da mesma palavra unidas (`quarta feira` vira `quarta-feira`; `côco` vira `coco`);
- variantes numeradas são **sinais diferentes** e ficam em pastas separadas (`feliz (1)`,
  `feliz (2)`), porque juntar duas formas incompatíveis numa classe só confunde o modelo;
- rótulo começando com `_` é reservado para classes próprias, como `_nada`.

### 3.4 Quem sinaliza

Os manifestos têm a coluna `sinalizador` (`minds_07`, `eqt_3`, `vlibrasil_2`). Ela é a base de
toda a avaliação: para medir o acerto numa pessoa nova, todos os vídeos dessa pessoa precisam
ficar fora do treino. No MINDS, as duas câmeras (Canon e Kinect) gravaram a mesma execução, então o
mesmo identificador nas duas mantém as duas gravações do mesmo lado da divisão.

### 3.5 A armadilha da câmera lenta

O V-LIBRASIL foi exportado à metade da velocidade. Medindo a velocidade dos punhos nas mesmas
palavras, ele saiu ~2,7x mais lento que a Incluir. Isso estragaria duas coisas: a janela da câmera
(que usa a duração mediana dos sinais) e o recorte de trechos parados (que mede velocidade). A
correção fica na extração: `PASSO_FRAMES = {"vlibrasil": 2}` faz o `1_extrair.py` usar 1 de cada 2
frames, mantendo o fps. Só o fator documentado (2x) foi corrigido. O resto (~1,4x) varia de
palavra para palavra e é ritmo das pessoas, que a reamostragem e a augmentation absorvem.

---

## 4. Extração de landmarks com o MediaPipe

### 4.1 Por que pontos e não pixels

Uma rede que aprende direto dos pixels do vídeo (CNN 3D, I3D) precisa de muitos exemplos e aprende
também o que não importa: fundo, roupa, luz, tom de pele. O MediaPipe já foi treinado pelo Google
em grandes volumes de imagens para localizar pontos do corpo. Usando a saída dele:

- cada frame passa de ~900 mil números (640×480×3) para algumas centenas;
- o modelo fica, na prática, independente de fundo, iluminação e aparência;
- dá para treinar com poucos vídeos e rodar em tempo real.

Em termos de aprendizado de máquina, isso é **transferência de aprendizado por extração de
features**. Um modelo grande, treinado em outra tarefa, fica congelado e produz uma representação
compacta. Só o modelo pequeno, em cima dessa representação, é treinado com os nossos dados. Com
poucos dados, quanto menos parâmetros precisam ser aprendidos do zero, menor o risco de decorar.

### 4.2 O que é extraído

A API usada é a **MediaPipe Tasks** (o antigo `mp.solutions`, Holistic e Hands, não existe mais
desde a versão 0.10.3x). São três modelos, em modo VIDEO:

| Modelo | Saída usada | Guardado no cache |
|---|---|---|
| `HandLandmarker` | 21 pontos 3D por mão, até 2 mãos, e a lateralidade | `mao_esq`, `mao_dir` (T, 21, 3) |
| `PoseLandmarker` (lite) | 33 pontos do corpo | `pose` (T, 33, 3) |
| `FaceLandmarker` | 478 pontos e 52 *blendshapes* | `rosto` (T, 20, 3) e `expressao` (T, 52) |

O **modo VIDEO** usa o resultado do frame anterior para rastrear a mão em vez de detectá-la do zero
a cada frame. Fica mais rápido e os pontos tremem menos. A exigência é que os timestamps sejam
sempre crescentes, garantida em `ExtratorLandmarks.processar`.

Três decisões no extrator:

- **Slot fixo por mão.** A mão que o MediaPipe diz ser a esquerda vai sempre para `mao_esq`. Se a
  ordem mudasse entre frames, o modelo veria a mão "pular" de posição no vetor. Se as duas mãos
  forem classificadas com o mesmo lado, a segunda vai para o slot livre.
- **Ausência como NaN.** Parte não detectada fica como NaN no cache, e só vira zero (com uma flag
  de presença) no cálculo das features. Isso mantém a diferença entre "não detectado" e "na
  origem" até o fim.
- **Só 20 dos 478 pontos do rosto.** Testa, olhos, sobrancelhas, nariz, boca, queixo, bochechas,
  têmporas e mandíbula (`ROSTO_IDX`). Eles bastam para saber onde as partes do rosto estão. A
  expressão vem resumida nos blendshapes. Guardar os 478 deixaria o cache ~20x maior.

Os **blendshapes** são 52 coeficientes de 0 a 1 com nomes como `browInnerUp` (sobrancelhas
levantadas), `jawOpen` e `cheekPuff`. Eles descrevem a expressão sem depender do tamanho ou da
posição do rosto na imagem. Em Libras, a expressão facial é gramatical (pergunta, negação,
intensidade) e alguns sinais só se distinguem por ela.

### 4.3 Cache e paralelismo

Os pontos brutos de cada vídeo vão para `dados/landmarks/<classe>/<fonte>__<id>.npz`, com fps,
largura, altura e o campo `versao`. A extração é a etapa mais cara e roda uma vez só. Mudanças nas
features só exigem treinar de novo. Se o que o MediaPipe salva mudar, `VERSAO_CACHE` sobe
(1 = pose e mãos; 2 = mais o rosto) e o `1_extrair.py` refaz só os arquivos de versão menor.

Um vídeo não depende do outro, então a extração é paralelizada por **processos**. Threads em Python
disputam o GIL e não rodam código Python de fato em paralelo; processos rodam, cada um num núcleo.
O limite nesta máquina é a memória, não os núcleos: cada processo carrega os três modelos e um
vídeo 1080p e ocupa ~950 MB. Com 16 processos em 15 GB de RAM, o systemd-oomd matou a sessão
inteira. Com 6 processos, a extração roda a ~1 vídeo/s.

---

## 5. Limpeza da sequência

Antes das features, a sequência bruta passa por quatro etapas, as mesmas no treino e na câmera.

**Correção de aspecto** (`corrigir_aspecto`). O MediaPipe devolve x como fração da largura e y
como fração da altura. Num vídeo 16:9, 0,1 em x vale 1,78x mais que 0,1 em y. Sem corrigir,
distâncias e rotações ficariam distorcidas e diferentes entre vídeos de resoluções diferentes. O
código multiplica x pela razão largura/altura.

**Interpolação de lacunas** (`interpolar_lacunas`). Em movimento rápido a mão borra e o detector a
perde por 1 a 3 frames. Buracos de até 6 frames (`MAX_LACUNA`), com detecção nos dois lados, são
preenchidos por interpolação linear. Buracos maiores são tratados como ausência real.

**Recorte sem mãos** (`recortar_sem_maos`). Nos vídeos da Incluir, a pessoa começa e termina com
as mãos abaixadas, fora do quadro. Esse trecho é removido, com 2 frames de margem.

**Recorte do trecho parado** (`recortar_parado`). No MINDS e na EQT a mão em repouso continua
visível, e o recorte anterior não remove nada. Sem tratar isso, o sinal ocuparia ~40% dos 32
passos e o resto seria a pessoa parada. O algoritmo:

1. calcula a velocidade dos dois punhos da pose em cada frame, em larguras de ombro (assim não
   depende de resolução nem de distância da câmera), suavizada por média móvel de 5 frames;
2. subtrai um piso de 0,01 (o tremor do detector com a pessoa parada);
3. acumula o movimento ao longo do vídeo e normaliza de 0 a 1;
4. mantém o trecho entre 5% e 95% do movimento acumulado, com 3 frames de margem.

Repouso não acumula movimento e sai. Uma pausa no meio do sinal fica, porque está entre dois
movimentos. No Kinect do MINDS, os vídeos de 5 s caem para ~2,8 s.

---

## 6. Features do método original

A função `features_por_frame` transforma cada frame em **344 números**. As escolhas seguem os
parâmetros fonológicos da Libras, que é como a linguística descreve um sinal: configuração de mão,
ponto de articulação, movimento, orientação e expressões não manuais.

### 6.1 Referenciais

A mesma pessoa a 1 m ou a 2 m da câmera produz coordenadas completamente diferentes. A solução é
descrever cada ponto num **referencial** ligado ao corpo, com origem e unidade de medida próprias:

- **Corpo:** origem no meio dos ombros, unidade = largura dos ombros.
- **Rosto:** origem na ponta do nariz, unidade = largura do rosto (bochecha a bochecha).
- **Mão:** origem no punho, unidade = distância do punho à base do dedo médio.

Trocar de referencial é subtrair a origem e dividir pela unidade. O resultado é invariante a
translação e escala: a feature descreve o sinal, não a posição da câmera. Frames sem detecção
usam a mediana do vídeo como referencial.

### 6.2 O vetor de 344

| Bloco | Tamanho | O que representa |
|---|---|---|
| Corpo | 14 | nariz, ombros, cotovelos e punhos (x, y) no referencial do corpo |
| Por mão: posição | 42 | os 21 pontos (x, y) no referencial do corpo: **ponto de articulação** |
| Por mão: forma | 63 | os 21 pontos (x, y, z) relativos ao punho, divididos pelo tamanho da mão: **configuração de mão** |
| Por mão: presença | 1 | 1 se a mão foi detectada, 0 se não |
| Por mão: mão no rosto | 12 | punho e 5 pontas dos dedos (x, y) no referencial do rosto |
| Por mão: contato | 1 | menor distância entre um ponto da mão e um ponto do rosto, em larguras de rosto |
| Rosto: forma | 40 | os 20 pontos (x, y) no referencial do rosto: inclinação e rotação da cabeça |
| Rosto: expressão | 51 | os blendshapes, sem o `_neutral`: **expressões não manuais** |
| Rosto: presença | 1 | 1 se o rosto foi detectado |

São 14 + 2 × 119 + 92 = 344. A **orientação** da palma fica implícita na forma 3D da mão. O
**movimento** vem do tempo (seção 7).

Algumas decisões nesse vetor:

- **Flags de presença.** Mão ausente vira zeros. Sem a flag, o modelo não teria como distinguir
  "mão na origem" de "mão não detectada".
- **Distância de contato com padrão 3,0.** Sem mão ou sem rosto, a distância vale 3 larguras de
  rosto (longe), e não 0, que significaria "encostando". O modelo poderia aprender o contato a
  partir das coordenadas, mas com poucos exemplos vale entregar a informação pronta. Limitação: a
  distância é medida na imagem 2D, então a mão *na frente* do rosto também conta como contato.
- **Referencial do rosto para a mão.** Muitos sinais diferem só pelo ponto do rosto em que a mão
  toca (queixo, bochecha, testa). O referencial dos ombros é grosseiro demais para isso.

---

## 7. O tempo: reamostragem e velocidade

**Reamostragem para 32 passos** (`reamostrar`). Cada vídeo tem uma duração e um fps, e cada pessoa
sinaliza num ritmo. Cada uma das 344 colunas é interpolada linearmente para 32 pontos igualmente
espaçados entre o início e o fim do sinal. Isso:

- deixa todas as amostras com o mesmo tamanho, o que permite empilhá-las em lotes;
- normaliza a velocidade global: o mesmo sinal feito rápido ou devagar ocupa os mesmos 32 passos.

O custo é perder a duração absoluta do sinal. Para sinais isolados, a forma do movimento importa
mais que a duração.

**Velocidade explícita** (`adicionar_velocidade`). Depois de reamostrar, cada passo recebe a
diferença em relação ao passo anterior: `v[t] = x[t] - x[t-1]`. O vetor por passo dobra para
**688**. A rede poderia aprender a derivar sozinha (uma convolução com pesos +1 e -1 faz isso), mas
com poucos dados cada coisa que não precisa ser aprendida libera capacidade para o resto. É a
mesma lógica da distância de contato.

A entrada final do modelo é uma matriz de **32 × 688** por vídeo.

---

## 8. O modelo de sinais

### 8.1 Arquitetura

`ModeloSinais` (em `comum.py`) tem ~263 mil parâmetros com 688 features e 65 classes:

```
entrada (lote, 32, 688)
  → LayerNorm(688) → Linear(688 → 128) → GELU → Dropout(0,3)
  → + Conv1D(128 → 128, kernel 5) → BatchNorm → GELU      (conexão residual)
  → GRU bidirecional (64 por sentido → 128 por passo)
  → [média no tempo ; máximo no tempo]                     (256)
  → Dropout(0,3) → Linear(256 → K)                         (logits, um por classe)
```

### 8.2 O que cada camada faz e por quê

**LayerNorm.** Normaliza cada vetor de entrada para média 0 e variância 1, com escala e
deslocamento aprendidos. As features têm escalas muito diferentes (coordenadas em larguras de
ombro, blendshapes de 0 a 1, flags 0/1). Sem normalizar, as de maior magnitude dominariam os
gradientes no início do treino.

**Linear + GELU.** Projeta as 688 features num espaço de 128 dimensões. Isso reduz parâmetros nas
camadas seguintes e força a rede a combinar features em vez de olhar cada uma isolada. GELU é uma
função de ativação suave parecida com ReLU (`x · Φ(x)`, onde Φ é a distribuição acumulada da
normal); na prática, treina de forma um pouco mais estável que a ReLU.

**Dropout.** Durante o treino, zera aleatoriamente 30% das ativações a cada passo. A rede não
pode depender de nenhum neurônio específico, o que funciona como uma média de muitas sub-redes e
reduz o sobreajuste. Na avaliação, o dropout é desligado.

**Conv1D com kernel 5 e conexão residual.** Uma convolução no eixo do tempo aplica o mesmo filtro
em cada janela de 5 passos vizinhos. Ela detecta padrões locais de movimento ("mão subindo", "dedo
fechando") onde quer que aconteçam no sinal. Essa propriedade se chama **equivariância a
translação**, e é o viés indutivo certo para eventos curtos. A conexão residual (`h + conv(h)`)
soma a saída da convolução à entrada: se a convolução não ajudar, a rede pode aprender a deixá-la
perto de zero, e o gradiente tem um caminho direto até as primeiras camadas. O BatchNorm normaliza
cada canal pelas estatísticas do lote, o que estabiliza o treino da convolução.

**GRU bidirecional.** Uma rede recorrente lê a sequência passo a passo e mantém um estado `h` que
resume o que veio antes. A GRU (*gated recurrent unit*) controla esse estado com duas portas:

```
z_t = σ(W_z x_t + U_z h_{t-1})              porta de atualização: quanto do estado trocar
r_t = σ(W_r x_t + U_r h_{t-1})              porta de reset: quanto do passado usar no candidato
ĥ_t = tanh(W x_t + U (r_t ⊙ h_{t-1}))       estado candidato
h_t = (1 - z_t) ⊙ h_{t-1} + z_t ⊙ ĥ_t        novo estado
```

As portas resolvem o problema do gradiente que some numa recorrência simples: quando `z_t` fica
perto de 0, o estado passa adiante quase intacto, e a informação do início do sinal chega ao fim.
A GRU tem 2 portas contra as 3 da LSTM, com menos parâmetros e desempenho parecido em sequências
curtas. É a GRU que aprende a **ordem** dos eventos: "subir e depois girar" é diferente de "girar e
depois subir", e a convolução de 5 passos sozinha não veria isso.

"Bidirecional" significa duas GRUs, uma lendo do início ao fim e outra do fim ao início, com as
saídas concatenadas. Isso vale porque o modelo sempre classifica uma janela inteira, já gravada.
Num sistema que precisasse decidir antes do fim do sinal, só a direção para a frente serviria.

**Por que GRU e não Transformer.** Transformers usam atenção entre todos os pares de passos e têm
pouco viés indutivo sobre sequências: aprendem a estrutura temporal a partir dos dados. Com muitos
dados isso é uma vantagem; com dezenas de vídeos por classe, uma rede recorrente pequena, que já
assume que a ordem importa, generaliza melhor. O vencedor do Kaggle ISLR (2023), com ~100 mil
vídeos, usou Transformer; aqui temos 2609.

**Pooling de média e máximo.** A GRU produz um vetor por passo; a classificação precisa de um vetor
por vídeo. A média resume o sinal inteiro; o máximo captura o momento mais marcante de cada
dimensão, onde quer que ele aconteça. Concatenar os dois dá 256 valores.

**Linear final e softmax.** A última camada produz um número (*logit*) por classe. A softmax
converte os logits em probabilidades: `p_k = exp(l_k) / Σ_j exp(l_j)`. A classe prevista é a de
maior probabilidade.

---

## 9. Treino

### 9.1 Função de perda

A perda é a **entropia cruzada**: para um exemplo da classe `y`, `L = -log p_y`. Ela é zero quando
o modelo dá probabilidade 1 à classe certa e cresce sem limite quando dá probabilidade perto de 0.
Minimizar a entropia cruzada é o mesmo que maximizar a verossimilhança dos rótulos.

**Label smoothing de 0,1.** Em vez de pedir probabilidade 1 na classe certa, o alvo vira 0,9 na
certa mais 0,1 dividido entre todas as K classes. O modelo deixa de ser empurrado a logits
infinitos. Isso reduz o excesso de confiança e deixa as probabilidades mais honestas, o que
importa porque a câmera decide pelo limiar de confiança (seção 11).

### 9.2 Otimizador e taxa de aprendizado

**AdamW** com taxa inicial 1e-3 e *weight decay* 1e-2. O Adam ajusta o passo de cada parâmetro pela
média móvel do gradiente (momento) e da variância do gradiente, o que funciona bem sem muita
calibração. O "W" indica *decoupled weight decay* (Loshchilov e Hutter, 2019): a cada passo, os
pesos encolhem um pouco em direção a zero, separado do gradiente. Isso é regularização: pesos
menores dão funções mais suaves, que generalizam melhor.

**Taxa com decaimento cosseno** (`CosineAnnealingLR`). A taxa cai de 1e-3 até perto de zero ao
longo das 150 épocas, seguindo `lr_t = lr_0 · (1 + cos(π t / T)) / 2`. Passos grandes no início
exploram; passos pequenos no fim refinam sem pular para fora do mínimo encontrado.

### 9.3 Data augmentation

Cada amostra é transformada aleatoriamente cada vez que é sorteada, a partir dos pontos brutos
(antes das features). O modelo nunca vê duas vezes exatamente a mesma entrada. Cada transformação
simula uma variação real que o modelo precisa ignorar:

| Transformação | Parâmetro | O que simula |
|---|---|---|
| Espelhamento | 50% das amostras | uma pessoa canhota fazendo o sinal |
| Recorte temporal | 75 a 100% do sinal, posição aleatória | a janela da câmera desalinhada com o sinal |
| Rotação | ±12° | câmera torta ou pessoa inclinada |
| Esticamento | ±10% em x e em y, independentes | corpos com proporções diferentes |
| Ruído gaussiano | σ 0,002 (mãos), 0,004 (pose), 0,001 (rosto); 0,02 nos blendshapes | o tremor do detector |
| Apagar a mão | 5% dos frames | falhas de detecção |
| Apagar o rosto | 3% dos frames | falhas de detecção |

Rotação e esticamento usam a mesma matriz em todas as partes, em torno do meio dos ombros, para a
mão continuar no mesmo lugar em relação ao rosto. O espelhamento inverte x e troca o que é pareado:
as mãos de slot, os ombros, cotovelos e punhos da pose, os olhos e cantos da boca do rosto e os
blendshapes `...Left` com `...Right`. Sem isso, a imagem espelhada teria o sorriso do lado errado.

### 9.4 Balanceamento

O `DatasetSinais` monta cada época com **exatamente 32 amostras por classe** (`--repeticoes`).
Classes com até 32 vídeos ciclam pelos seus vídeos; classes com mais sorteiam um vídeo a cada
amostra. Sem isso, uma classe com 60 vídeos teria o dobro do peso de uma com 30 no gradiente, e o
modelo seria puxado para prever as classes grandes. Com 65 classes, cada época tem 2080 amostras.

### 9.5 Divisão treino e teste

A divisão é sempre **por vídeo**, nunca por frame ou janela: janelas do mesmo vídeo são quase
idênticas, e uma no treino com outra no teste daria um acerto otimista. Mais que isso, a divisão é
**por pessoa**: as pessoas de `--val-sinalizadores` saem inteiras do treino.

Há dois modos:

- `dividir_fixo` (`--videos-por-classe 50`, vocabulário de 20): exatamente 50 vídeos por classe no
  treino. Depois de tirar a pessoa de teste, sai 1 repetição por vez da pessoa com mais vídeos
  naquela classe. Assim nenhuma classe fica mais bem ensinada só por ter mais dados.
- `dividir` (`--videos-por-classe 0`, vocabulário de 65): as pessoas de teste saem inteiras e
  todo o resto vai para o treino. O balanceamento por época (9.4) cuida das diferenças de tamanho.

### 9.6 Checkpoint e early stopping

A cada época o modelo é avaliado no teste. O checkpoint é salvo quando a **perda** de teste
melhora, e o treino para depois de 30 épocas sem melhora (*early stopping*). A escolha da perda em
vez da acurácia tem um motivo medido: com poucos vídeos de teste, a acurácia anda em degraus e
empata cedo, e o critério "salvar quando melhorar" guardava um modelo das primeiras épocas, com
confiança de ~25% na câmera. A perda é contínua e melhora também quando a probabilidade da classe
certa sobe, que é o que a câmera usa.

Limitação conhecida: o mesmo conjunto escolhe o checkpoint e mede o resultado, o que deixa os
números um pouco otimistas. O correto seria separar uma pessoa só para validação.

### 9.7 Desempenho do treino

O modelo é pequeno. Numa GPU, um passo leva ~11 ms com lote de 32 ou de 256: a GPU passa a maior
parte do tempo esperando. O gargalo é a CPU preparando os lotes (augmentation e features em
Python, ~0,8 ms por amostra). Por isso:

- `--workers`: vários processos preparam os próximos lotes enquanto a GPU treina o atual. Cada
  processo recebe uma cópia do dataset e uma semente própria (`semear_worker`); sem isso, todos
  sorteariam as mesmas augmentations.
- `--lote 128`: menos passos por época com o mesmo custo por passo.

Na RTX 5060, um treino do vocabulário de 65 leva de 2 a 3,6 minutos (~2 s por época, 70 a 130
épocas até o early stopping). Cada worker carrega o PyTorch e uma cópia dos dados: dois treinos em
paralelo com 8 workers cada passaram de 10 GB de RAM. Com 4 workers, cabem.

---

## 10. Método CM: configurações de mão

### 10.1 A ideia

No método original, o modelo de sinais recebe os 21 pontos crus de cada mão e precisa descobrir
sozinho, a partir de algumas dezenas de vídeos por sinal, quais formas de mão importam. A
linguística da Libras já organiza essas formas: a tabela de Pimenta e Quadros tem **61
configurações de mão**, e cada sinal usa uma ou algumas delas.

O método CM divide o problema como a fonologia divide:

1. um **classificador de configurações**, treinado numa base própria (LIBRAS-HC-RGBDS-2011), olha
   uma mão num frame e diz qual das 61 configurações ela faz;
2. o **modelo de sinais** recebe, a cada frame, a configuração de cada mão, a posição, a
   orientação e o contexto do corpo e do rosto, e aprende o sinal como uma sequência de
   configurações em lugares e movimentos.

É transferência de conhecimento de novo, desta vez de uma tarefa vizinha e mais simples. O que o
classificador aprendeu com 6 pessoas fazendo as 61 configurações vira uma representação compacta
e com significado, que o modelo de sinais não precisa reaprender a partir dos poucos vídeos de
cada sinal.

### 10.2 A base de configurações e a extração (`cm_1_extrair_hc.py`)

O LIBRAS-HC-RGBDS-2011 (Porfirio et al., UFPR, 2013) tem as 61 configurações feitas por 6 pessoas,
2 tomadas cada, gravadas com Kinect em arquivos `.oni`. O script tira as imagens coloridas de
dentro desses arquivos sem precisar do OpenNI e roda só o `HandLandmarker`.

Os atores fazem a configuração com a mão levantada no centro da imagem e a outra abaixada. Com duas
mãos detectadas, o script fica com a mais alta, e só se o punho estiver acima de 85% da altura da
imagem (descarta a mão em repouso). Resultado: 727 vídeos com mão (5 do pacote estão vazios),
76.439 frames.

### 10.3 Forma canônica da mão (`forma_canonica`)

O classificador precisa reconhecer a configuração independentemente de onde a mão está, de que
tamanho aparece e de para onde a palma aponta. Nas gravações do HC, os atores giram a mão de
propósito. A forma é descrita num **referencial da própria mão**:

```
y = unitário(base do dedo médio − punho)                    para onde a mão aponta
x = unitário(base do indicador − base do mindinho), sem a componente em y   atravessa a palma
z = x × y                                                   normal da palma
```

Os 20 pontos (sem o punho) são escritos nessa base e divididos pelo tamanho da mão. Isso remove
posição, escala e rotação. Junto vão duas famílias de features que já são invariantes por
construção:

- **15 ângulos:** o cosseno do ângulo em cada articulação (3 por dedo), que mede o quanto cada dedo
  está dobrado;
- **10 distâncias:** entre cada par das 5 pontas dos dedos, em tamanhos de mão (pinça, dedos
  juntos ou abertos).

São 60 + 15 + 10 = **85 números por mão**.

**Por que o espelho é trocar o sinal de z.** A mão esquerda é o espelho da direita. Ao espelhar a
imagem, os eixos x e y, que são diferenças entre pontos, espelham junto com a mão. O eixo z, que é
um produto vetorial, não espelha da mesma forma (o produto vetorial de dois vetores refletidos é o
reflexo com o sinal trocado). O efeito líquido é que, no referencial da mão, a mão espelhada tem as
mesmas coordenadas x e y e a coordenada z com o sinal trocado. Ângulos e distâncias não mudam.

**Profundidade.** O z do MediaPipe está "na escala de x", que já foi multiplicado pela razão de
aspecto. Sem multiplicar z também (`mao_metrica`), a profundidade teria escalas diferentes nas
imagens 4:3 do HC e nos vídeos 16:9 dos sinais.

### 10.4 O classificador (`cm_2_treinar_configuracoes.py`)

`ClassificadorCM` é uma MLP (rede totalmente conectada) com ~129 mil parâmetros:

```
85 → LayerNorm → 256 → GELU → Dropout → 256 → GELU → Dropout → 128 (embedding) → GELU
   → Dropout → 61 (logits)
```

Cada **frame** é um exemplo: a configuração é estática dentro de um vídeo do HC. Detalhes do treino:

- **Margem de 10%.** Os primeiros e últimos 10% dos frames com mão são descartados: a mão ainda
  está subindo para a posição ou descendo.
- **Peso por classe.** Cada exemplo pesa `1 / (frames da classe)` na entropia cruzada, para que
  configurações com vídeos mais longos não dominem.
- **Augmentation:** ruído de ~3% do tamanho da mão nos pontos, escala aleatória de 0,7 a 1,3 na
  profundidade (o z do MediaPipe é a coordenada menos confiável) e espelho (z com sinal trocado) em
  metade dos exemplos.
- 60 épocas, AdamW com taxa 2e-3, decaimento cosseno, label smoothing 0,1.

Medido com a pessoa 6 fora do treino: **66% por frame, 86% no top-3 por frame e 89% por vídeo**
(média das probabilidades dos frames). Os erros caem quase sempre entre configurações vizinhas na
tabela, que diferem por um detalhe de um dedo (CM 60 → 59, CM 18 → 17, CM 43 → 42). O modelo usado
pelo método de sinais é treinado depois com as 6 pessoas.

**Simetrização na inferência** (`ReconhecedorCM.representar`). O treino com espelho aleatório só
deixa o classificador aproximadamente igual para as duas mãos (88% de concordância medida). Na
inferência, cada mão é avaliada duas vezes, como está e espelhada, e a saída é a média. Isso torna
o resultado exatamente simétrico.

### 10.5 Duas representações da configuração

- **`prob`:** as 61 probabilidades da softmax. É interpretável ("CM 23 com 80%") e carrega a
  incerteza: uma mão entre duas configurações vizinhas aparece como duas probabilidades médias.
- **`emb`:** o vetor interno de 128 valores, antes da última camada. Tem mais informação e mantém
  semelhanças contínuas entre configurações, mas é menos estruturado.

### 10.6 Features do modelo de sinais CM (`features_cm_por_frame`)

| Bloco | Tamanho | O que representa |
|---|---|---|
| Corpo | 14 | igual ao método original |
| Rosto | 6 | nariz no referencial do corpo (2), largura do rosto (1), inclinação da cabeça pela linha dos olhos (cos e sen) e presença |
| Por mão: presença | 1 | |
| Por mão: punho no corpo | 2 | ponto de articulação |
| Por mão: centro no rosto | 2 | base do dedo médio no referencial do rosto |
| Por mão: contato | 1 | menor distância mão-rosto, igual ao original |
| Por mão: orientação | 6 | os eixos x e y da mão (3D): orientação da palma |
| Por mão: configuração | 61 ou 128 | saída do classificador |

Com `prob`: 20 + 2 × 73 = **166 por frame**, 332 com a velocidade. A orientação entra separada
porque o classificador a removeu de propósito, e ela é outro parâmetro da Libras que distingue
sinais. O modelo de sinais é o mesmo `ModeloSinais`, com a mesma divisão, balanceamento, laço de
treino e relatório do `2_treinar.py` (o `cm_3` importa esse arquivo). Só a entrada muda, o que
torna a comparação entre os métodos justa.

A configuração é calculada uma vez por frame, ao carregar os vídeos. Na augmentation, as
configurações das duas mãos trocam de slot junto com as mãos no espelhamento. Rotação e
esticamento não mudam a configuração (ela vive no referencial da mão); a orientação é recalculada
a partir dos pontos já transformados.

Com `--com-originais`, as 344 features do método original são somadas às do CM (510 por frame).

---

## 11. Tempo real

No treino, cada vídeo é um sinal recortado. Na câmera chega um fluxo contínuo, sem marcação de
início nem de fim. O `3_tempo_real.py` (e o `cm_4_tempo_real.py`, igual na lógica) resolve com uma
janela deslizante:

1. cada frame passa pelo mesmo `ExtratorLandmarks` da extração;
2. um buffer guarda os últimos N segundos, com N = **mediana da duração dos sinais de treino**,
   gravada no checkpoint;
3. a cada 2 frames, se o buffer tem pelo menos 8 frames e há mão em mais de 60% deles, a janela
   passa pelo mesmo `limpar` e `preparar_sequencia` do treino e pelo modelo;
4. um sinal só é aceito quando a mesma classe vence **4 predições seguidas** (`--estabilidade`) com
   confiança de pelo menos **0,7** (`--limiar`). Uma predição isolada oscila muito;
5. ao aceitar, o buffer é limpo para o mesmo sinal não ser contado duas vezes. Abaixar as mãos
   libera repetir a mesma palavra.

O recorte temporal da augmentation (75 a 100% do sinal) existe por causa desta etapa: a janela da
câmera quase nunca pega o sinal alinhado como no vídeo de treino.

Classes com `_` no nome são treinadas mas nunca exibidas. A softmax sempre distribui 100% entre as
classes que conhece, então sem uma classe `_nada` (pessoa parada, coçando o rosto, gesticulando à
toa) o modelo é obrigado a escolher um sinal mesmo quando não há sinal. Essa classe ainda não foi
gravada.

Na tela, o sufixo de variante é removido (`feliz (2)` aparece como `feliz`). No método CM, a tela
mostra também a configuração vista em cada mão. A ~13 a 20 fps em 1080p, capturar a webcam em
640×480 deixa folga.

---

## 12. Avaliação e resultados

### 12.1 Protocolo

O número que importa é o acerto numa pessoa nunca vista, porque é a situação da câmera. A
comparação entre métodos é **pareada**: dentro de cada rodada, as variantes usam a mesma divisão e
as mesmas sementes, e só as features mudam. Assim, a diferença medida vem do método, não da sorte
da divisão. Métricas:

- **top-1:** a classe mais provável é a certa;
- **top-5:** a certa está entre as 5 mais prováveis. Mostra se o modelo está perto ou perdido.

### 12.2 Resultados

Vocabulário de 20 classes (MINDS), 3 rodadas com uma pessoa fora cada:

| Variante | Top-1 na pessoa nova |
|---|---|
| original | 99,0% |
| CM prob | 99,7% |
| CM emb | 98,0% |
| CM + originais | 100% |

Tudo satura: com 11 pessoas no treino e 20 classes, as diferenças são de 0 a 5 vídeos em 100, que
é ruído.

Vocabulário de 65 classes, 5 rodadas (validação cruzada nas 5 pessoas da EQT-UECE, cada rodada tira
também uma pessoa do MINDS):

| Variante | MINDS (11 pessoas no treino) | EQT-UECE (4 pessoas no treino) |
|---|---|---|
| original | 98,8% | 78,8% |
| CM prob | 95,4% | **84,3%** |
| CM emb | 97,8% | 76,6% |
| CM + originais | 98,8% | 80,9% |

### 12.3 Interpretação

O CM prob ganha onde há poucas pessoas no treino (EQT: +5,5 pontos em média, melhor em 4 das 5
pessoas, empate na quinta) e perde um pouco onde há muitas (MINDS: -3,4). A explicação proposta: a
configuração de mão chega pronta, aprendida com outras 6 pessoas, e isso compensa a falta de
variedade de mãos no treino de sinais. Com 11 pessoas, o modelo original aprende essa variedade
sozinho a partir dos pontos crus, que têm detalhes que o classificador de 61 categorias descarta.

Os ganhos concentram-se em sinais que se distinguem pela forma da mão: `anterior` (6 → 13 de 30),
`próxima` (15 → 22), `oscilar` (25 → 41 de 60). Sinais como `energia` e `religar` continuam
difíceis para todas as variantes.

O `emb` e o `+ originais` têm mais features e ficaram abaixo do `prob` na EQT. Uma hipótese, não
testada, é que mais dimensões com só 4 pessoas facilitem decorar as pessoas do treino. As 61
probabilidades funcionam como um gargalo de informação com significado.

### 12.4 Em relação à literatura

No MINDS-Libras, o melhor resultado publicado com pessoa fora do treino é 94% ± 4 (Dos Santos et
al., 2026, landmarks do MediaPipe desenhados como imagem e ResNet-18 pré-treinada, LOPO com as 12
pessoas). Os nossos 98,8% não são diretamente comparáveis: testamos 5 pessoas, o teste escolhe o
checkpoint e o treino tem vídeos de outras bases. A ideia do CM tem um parente próximo em Kezar et
al. (EACL 2023), que usam traços fonológicos (configuração de mão, locação) como saídas extras de
treino e ganham ~9 pontos no WLASL, um ganho da mesma ordem do nosso na EQT.

---

## 13. O que ainda não está pronto

- **Webcam real:** os dois scripts de tempo real foram testados só com vídeos no lugar da câmera.
- **Classe `_nada`:** não gravada. Sem ela, o modelo vê sinais em qualquer gesto.
- **Validação separada do teste:** hoje o teste escolhe o checkpoint.
- **Vocabulário grande:** com ~1 vídeo por classe (Incluir, V-LIBRASIL), a classificação com
  softmax decora. Os caminhos discutidos são k-NN com DTW como linha de base e *metric learning*
  (embeddings com busca pelo vizinho mais próximo), que permite acrescentar sinais sem treinar de
  novo.
- **Reconhecimento contínuo:** frases sem marcação de início e fim (as frases da EQT-UECE, com
  `--com-frases`) pediriam outra formulação, como a perda CTC.
- **Linha de base da expressão por pessoa:** o rosto neutro muda de pessoa para pessoa (no
  sinalizante da Incluir, `mouthShrugLower` fica alto mesmo em repouso). Subtrair o neutro de cada
  pessoa deixaria só a variação, que é o que carrega significado.
