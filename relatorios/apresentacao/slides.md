---
marp: true
size: 16:9
paginate: true
---

<!-- _class: titulo -->

# Reconhecimento de sinais dinâmicos de Libras: pontos crus ou configurações de mão?

Piedro Rockembach

GRV, PUCRS

7 de dezembro de 2026

---

# O problema

Dado um vídeo curto de uma pessoa fazendo **um** sinal, dizer qual sinal é.

- O sinal é **dinâmico**: a mesma forma de mão com outro movimento é outro sinal.
- A métrica que importa é o acerto numa **pessoa que o modelo nunca viu**, porque é quem vai estar na câmera.
- A restrição que guia tudo é a **falta de vídeos por sinal**: na maior base que juntamos (Incluir Tecnologia), 965 de 1069 sinais têm um único vídeo.

Pergunta deste trabalho: entregar ao modelo a **configuração de mão** já classificada ajuda a reconhecer sinais de pessoas novas?

---

# Bases: poucas têm várias pessoas por sinal

| Base | Conteúdo | Pessoas por sinal |
|---|---|---|
| Incluir Tecnologia (YouTube) | 1069 sinais, 1187 vídeos | 1 |
| V-LIBRASIL (UFPE) | 1364 palavras | 3 |
| **MINDS-Libras** (UFMG) | 20 sinais × 5 repetições | **12** |
| **LIBRAS-EQT-UECE** (UECE) | 45 palavras isoladas × ~6 repetições | **5** |
| LIBRAS-HC (UFPR) | 61 configurações de mão | 6 |

Vocabulário de trabalho: **65 classes, 2609 vídeos** (20 do MINDS + 45 da EQT-UECE).

<p class="nota">Todas as bases passam por um adaptador e caem numa pasta única de classes, com regras de rótulo comuns e a coluna "quem sinaliza" em cada vídeo.</p>

---

# Pipeline

<div class="fluxo">
<span>vídeo</span><i>→</i><span>MediaPipe: mãos, corpo e rosto</span><i>→</i><span>cache de pontos</span><i>→</i><span>limpeza e recorte do trecho parado</span><i>→</i><span>features por frame</span><i>→</i><span>32 passos + velocidade</span><i>→</i><span>modelo temporal</span><i>→</i><span>sinal</span>
</div>
- **Pontos em vez de pixels:** o MediaPipe congelado faz o trabalho pesado; o modelo treinado tem ~263 mil parâmetros. Fica independente de fundo, luz e roupa, e treina com poucos vídeos.
- Treino e câmera usam **o mesmo código** de pré-processamento.
- Em tempo real: janela deslizante, sinal aceito após 4 previsões iguais com confiança ≥ 0,7.

---

# Método original: features guiadas pela fonologia

| Parâmetro da Libras | Como entra (344 números por frame) |
|---|---|
| Configuração de mão | 21 pontos 3D relativos ao punho, em tamanhos de mão |
| Ponto de articulação | mão no referencial dos ombros e no referencial do rosto, distância mão-rosto |
| Movimento | sequência de 32 passos + diferença entre passos |
| Orientação | implícita nos pontos 3D da mão |
| Expressão não manual | 51 blendshapes + 20 pontos do rosto |

<p class="nota">Cada referencial tem origem e unidade próprias (ombros, nariz, punho): a feature descreve o sinal, não a distância da câmera.</p>

---

# Modelo e treino

<div class="cols" markdown="1">
<div markdown="1">

**Modelo** (igual nos dois métodos)

- Linear → Conv1D residual (padrões curtos)
- GRU bidirecional (ordem dos eventos)
- pooling média + máximo → classes

GRU em vez de Transformer: com dezenas de vídeos por classe, o viés de sequência generaliza melhor.

</div>
<div markdown="1">

**Treino**

- augmentation: espelho, recorte de 75 a 100%, rotação ±12°, ruído, falhas de detecção
- 32 amostras por classe por época
- AdamW, label smoothing 0,1, LR cosseno
- early stopping pela perda
- divisão **por pessoa**

</div>
</div>

---

# Método CM: configuração de mão como etapa intermediária

1. Um **classificador de configurações** olha uma mão num frame e diz qual das **61 configurações** (tabela de Pimenta e Quadros) ela faz. Treinado no LIBRAS-HC, com outras 6 pessoas.
2. O **modelo de sinais** recebe, a cada frame, a configuração de cada mão (61 probabilidades), a posição, a orientação da palma e o rosto: 166 números por frame em vez de 344.

O modelo de sinais deixa de aprender formas de mão a partir dos poucos vídeos de cada sinal: recebe a forma já organizada nas categorias da fonologia.

Variantes testadas: *CM prob* (61 probabilidades), CM emb (vetor interno de 128), CM + originais (as duas entradas juntas).

---

# Classificador de configurações

<div class="cols" markdown="1">
<div markdown="1">

- Forma no **referencial da própria mão**: sem posição, tamanho nem orientação (os atores giram a mão).
- Mais 15 ângulos de articulação e 10 distâncias entre pontas.
- Mão esquerda = espelho da direita: no referencial da mão, basta trocar o sinal de z.
- MLP de ~129 mil parâmetros, um frame por exemplo.

</div>
<div markdown="1">

Pessoa 6 fora do treino:

<p class="grande">89%</p>

por vídeo (66% por frame)

Os erros ficam entre configurações vizinhas na tabela (60→59, 18→17, 43→42).

</div>
</div>

---

# Como medimos

- **Comparação pareada:** em cada rodada, as 4 variantes usam a mesma divisão e as mesmas sementes. Só a entrada muda.
- **Pessoa nova:** em cada rodada, pessoas inteiras ficam fora do treino e só no teste.
- **Vocabulário de 20** (MINDS): 3 rodadas, 11 pessoas no treino.
- **Vocabulário de 65** (MINDS + EQT-UECE): 5 rodadas, uma para cada pessoa da EQT-UECE (validação cruzada) e mais uma do MINDS. Treino com 11 pessoas do MINDS e só **4 da EQT-UECE**.

<p class="nota">Cada treino leva de 2 a 4 minutos numa RTX 5060.</p>

---

# Com 20 classes, todos os métodos saturam

| Variante | Top-1 na pessoa nova (média de 3) |
|---|---|
| original | 99,0% |
| CM prob | 99,7% |
| CM emb | 98,0% |
| CM + originais | 100% |

Diferenças de 0 a 5 vídeos em 100: ruído. Com 11 pessoas no treino e 20 classes, o problema ficou fácil demais para separar os métodos. Daí o vocabulário de 65.

---

# Com 65 classes, o CM ganha onde há poucas pessoas

| Variante | MINDS (11 pessoas no treino) | EQT-UECE (4 pessoas no treino) |
|---|---|---|
| original | 98,8% | 78,8% |
| *CM prob* | 95,4% | ***84,3%*** |
| CM emb | 97,8% | 76,6% |
| CM + originais | 98,8% | 80,9% |

- EQT-UECE: **+5,5 pontos** em média; top-5 de 96,3% para 97,8%.
- MINDS: **-3,4 pontos**, quase tudo em duas pessoas (`minds_02`: 92% contra 100%).

<p class="nota">Top-1 médio na pessoa nova, 5 rodadas.</p>

---

# Na EQT-UECE, o CM ajuda mais quem o original erra mais

![](eqt_por_pessoa.svg)

Ganho em 4 de 5 pessoas, empate na quinta. Quanto pior o original na pessoa, maior o ganho.

---

# Onde o CM ajuda e o que ninguém resolve

<div class="cols" markdown="1">
<div markdown="1">

**Maiores ganhos** (acertos, 5 rodadas)

| Sinal | Original | CM prob |
|---|---|---|
| anterior | 6/30 | *13/30* |
| próxima | 15/30 | *22/30* |
| oscilar | 25/60 | *41/60* |
| dez, quinze, trinta | 69/90 | *83/90* |

Sinais que se distinguem pela forma da mão.

</div>
<div markdown="1">

**Difíceis para todas as variantes**

- `energia`: ~16/30 (vira `sim`, `dez`, `medo`)
- `religar` ↔ `anterior`: 3 a 8/30
- `instável` → `ruim`

Provável explicação: diferenças de movimento e de expressão sutis, com 4 pessoas no treino.

</div>
</div>

---

# Em relação aos trabalhos com Libras

| Trabalho | Técnica | Pessoa nova |
|---|---|---|
| Dos Santos et al. (2026) | pontos do MediaPipe como imagem + ResNet-18 | MINDS 94% ± 4; LIBRAS-UFOP 91% ± 4 |
| Alves et al. (2024) | idem, com OpenPose | MINDS 93 a 94%; UFOP 82% |
| I3D leve (WebMedia 2025) | vídeo RGB, I3D pré-treinada | MINDS 92,5% |
| **Este trabalho** | pontos + GRU; CM prob | MINDS 95 a 99%; EQT 79 a 84% |

- No MINDS estamos no mesmo patamar, mas o nosso protocolo é mais favorável: 5 de 12 pessoas testadas, teste escolhe o checkpoint, vídeos de outras bases no treino.
- Ideia próxima do CM: Kezar et al. (EACL 2023) usam traços fonológicos como saídas extras e ganham ~9 pontos no WLASL.

---

# Limitações e próximos passos

**Limitações**

- O teste também escolhe o checkpoint (números um pouco otimistas para todos).
- Vídeos de estúdio; nada testado com webcam real; sem classe `_nada`.

**Propostas para discutir**

1. LOPO completo no MINDS, com validação separada: comparação direta com os 94% publicados.
2. Rodar os dois métodos no **LIBRAS-UFOP** (pares mínimos, 5 pessoas): teste natural para o CM.
3. CM em multitarefa (configuração como saída extra), no estilo de Kezar et al.
4. Testar com webcam e gravar a classe `_nada`.
