# Perceção visual traseira do ATLASCAR2

**Veículos Autónomos 2026/2027 · Grupo 06** — João Tomás (119137) · Tomás Frade (113507)

O sistema vê o que se passa atrás do ATLASCAR2 e avisa o condutor. Junta uma câmara traseira, um LiDAR e o
GNSS/INS do carro, em ROS 2 (Jazzy) e Docker, e tem uma aplicação para analisar as gravações sem ROS.

- **Deteta e segue** veículos, duas rodas, peões e sinais de trânsito portugueses.
- **Lê o pavimento:** linhas da faixa, passadeiras, guias de abrandamento e linhas de paragem.
- **Avisa** de um veículo demasiado perto, no ângulo morto ou em rota de colisão.
- **Ajuda em duas manobras:** mudar de faixa e estacionar em marcha-atrás.

![Volta de 21/12/2026: fila estacionada, veículo atrás com guias de abrandamento, e estacionamento](docs/img/demo.webp)

*Volta de 21/12/2026, com as matrículas desfocadas.*

**Conteúdo:** [Como funciona](#como-funciona) · [Resultados](#resultados-na-volta-de-21122026) ·
[Como correr](#como-correr) · [Aplicação sem ROS](#aplicação-sem-ros) · [Tópicos](#tópicos-principais) ·
[Dados](#dados) · [Estrutura](#estrutura-do-repositório) · [Limitações](#limitações)

**Documentos da parte 1:** [Plano de projeto](entrega/Plano_de_Projeto_G6.pdf) ·
[Relatório](entrega/Relatorio_G6.pdf) · [Apresentação](entrega/Apresentacao_G6.pdf)

## Como funciona

```
câmara ------------ imagem ------------------> percecao --> visualizador (imagem anotada, 3D)
LiDAR ---> solo e obstáculos ---> objetos ---->    |   \--> reacao (avisos e comandos)
GNSS/INS + CAN + encoder --> localizacao ----->    \--> grelha local --> planeador (A*)
```

| Sensor | Para que serve |
|---|---|
| **Câmara** Orbbec Astra Pro, 1280×720 a 15 imagens/s | o que é cada objeto, linhas, marcas no chão e sinais |
| **LiDAR** Velodyne VLP-16 | distância medida até 18 m, obstáculos sem nome (muros, pilaretes) e objetos fora da imagem |
| **GNSS/INS** NovAtel, com **encoder** da roda | velocidade com sinal, posição, rumo e mapa da volta |
| **CAN** do carro | ângulo do volante, para as linhas-guia do estacionamento |

Se um sensor faltar, o resto continua: sem LiDAR a distância vem da câmara, e sem GNSS a velocidade é estimada
pelo movimento do chão na imagem.

### Objetos, distância e avisos

- **Deteção:** YOLO11m com seguimento ByteTrack. A câmara decide o que é o objeto; o LiDAR, a que distância está.
- **Parado ou a andar:** cada veículo é seguido no chão, descontando o nosso andamento e as curvas. Se fica no mesmo
  sítio está parado (a cinzento, sem dar avisos); senão anda (a azul), no nosso sentido ou em sentido contrário. Enquanto
  não se sabe, o painel conta-o como *por saber*.
- **Veículo atrás:** avisa abaixo da regra dos 2 segundos. As distâncias contam até ao para-choques.
- **Perigo:** tempo até à colisão (TTC) de 1 s ou menos, confirmado em três imagens seguidas.
- **Sinais:** um detetor e dois classificadores treinados por nós (43 tipos europeus e 159 portugueses). Sem
  acordo entre eles, mostra só a categoria.

### Linhas e marcas no chão

A imagem é passada para vista de cima e as linhas são procuradas pelo contraste com o asfalto dos dois lados,
com parábolas ajustadas por RANSAC, como na Aula 5. Cada uma é classificada em contínua ou tracejada. As marcas
transversais distinguem-se pelo espaçamento: três ou mais barras regulares são passadeira, pares quase colados são
guias de abrandamento, e uma barra sozinha é linha de paragem. As guias só contam sobre chão liso e bem mais escuro do
que a tinta, para não as confundir com a calçada.

### Mudança de faixa

Em cada imagem são geradas trajetórias candidatas (Frenet, perfil quíntico) para ficar, ir para a esquerda ou para a
direita, em 3, 4 e 5 s. Uma candidata é excluída se se cruza com um veículo, se deixa menos de 1 s a quem vem na
outra faixa ou se atravessa uma linha contínua. Cada lado fica:

| Estado | Quando |
|---|---|
| **livre** | viu-se lá uma linha tracejada branca durante 2 s, nos últimos 5 s, e não vem ninguém |
| **ocupado** | há um veículo ao lado ou a aproximar-se, ou carros parados nesse lado |
| **proibido** | linha contínua |
| **incerto** | não se viu nenhuma faixa: pode ser só o passeio |

![Trajetórias em quatro instantes: a verde a escolhida, a cinzento as válidas, a vermelho as excluídas](docs/img/manobras.jpg)

Em paralelo, a **grelha local** (0,2 m por célula, até 35 m para trás) marca o que está ocupado, livre ou não visto, e o
planeador A* da disciplina procura nela um caminho para a faixa do lado.

![Grelha local e caminho do A* em dois instantes](docs/img/grelha.jpg)

### Estacionamento

Liga-se sozinho em marcha-atrás. Mostra a distância em três setores (verde a menos de 3 m, amarelo a 1,5 m, vermelho a
0,6 m), com um bip cada vez mais rápido, e linhas-guia que curvam com o volante. Os obstáculos que saem da imagem
ficam em memória enquanto o carro recua.

### Posição dos sensores

As distâncias dependem da posição exata da câmara: um grau de inclinação são cerca de 10 % de erro a 10 m.
`tools/calibrar_montagem.py` mede a posição da câmara e do LiDAR a partir de uma volta, sem alvos, alinhando a tinta da
estrada vista pelos dois. Em 21/12 a câmara estava a 1,72 m do chão.

![Calibração: a vermelho a tinta que o LiDAR vê, sobre a tinta da imagem](docs/img/calibracao_montagem.jpg)

## Resultados na volta de 21/12/2026

11 minutos pela cidade e pelo campus, com a câmara, o LiDAR e o GNSS na mesma gravação (9894 imagens). Foi analisada
depois, na aplicação, imagem a imagem.

![Passadeira numa lomba, guias de abrandamento com veículo atrás, peões numa passadeira e estacionamento](docs/img/volta_instantes.jpg)

| | Resultado |
|---|---|
| Avisos | 17, todos reais (veículo atrás ou no ângulo morto); nenhum por carros estacionados |
| Passadeiras | 48 deteções, todas reais |
| Linhas de paragem | 25 deteções: 24 reais e uma duvidosa |
| Sinais (83 passagens) | 37 com o nome certo, 14 com o nome errado, 32 só com a categoria |
| Distância da câmara, comparada com o LiDAR | erro mediano de 11 % |
| Velocidade estimada pela câmara, comparada com o INS | 98 % |
| Deteção de veículos, em 150 imagens | precisão 0,90 · recall 0,86 (em relação ao YOLO11x, um modelo maior) |
| Deteção de peões, nas mesmas imagens | precisão 0,97 · recall 0,67 |
| Veículos estacionados (103, vistos à mão) | dados como *a andar* em 2 a 4 % das imagens; *por saber* em 21 a 36 % |
| Veículos em movimento (21, vistos à mão) | dados como *parado* em 5 a 14 %, com as paragens no trânsito incluídas; *por saber* em 12 a 22 % |
| Estacionamento | ligou-se nas três marchas-atrás, e só nelas |
| Tempo do YOLO11m por imagem (RTX 5060 portátil) | 17 ms; 8 ms com TensorRT |

Os avisos, as marcas no chão e os sinais foram conferidos à mão, nas imagens. A deteção foi comparada com outro modelo, e
não com uma anotação manual.

**Mudança de faixa** (5921 imagens com trajetórias candidatas):

| | livre | ocupado | proibido | incerto |
|---|---|---|---|---|
| Esquerda | 21 % | 39 % | 19 % | 21 % |
| Direita | 1 % | 45 % | 9 % | 45 % |

- **Trajetória válida:** existe em todas as imagens, porque ficar na faixa nunca é excluído. As outras foram excluídas por
  não se ver faixa (55 % das imagens), por veículos vistos pela câmara (46 %), por linha contínua (23 %), pelo LiDAR (16 %)
  e por carros parados ao lado (15 %).
- **Lado livre:** nos 22 períodos em que a esquerda esteve livre havia sempre estrada. A direita esteve livre 5,5 s, dos
  quais 1,6 s por engano, por causa de uma linha gasta junto ao lancil.
- **De onde vem a estrada:** das linhas que a câmara vê (largura medida: 3,36 m). A posição do GNSS não chega para
  escolher a faixa: sem RTK, o desvio-padrão foi de 0,3 a 0,4 m em mediana e de 12 a 15 m à saída do edifício.

![Percurso da volta, com os avisos onde aconteceram](docs/img/mapa_volta.png)

*O mapa mostra 14 avisos porque junta os repetidos no mesmo sítio.*

## Como correr

É preciso Docker (Ubuntu 24.04, ou Windows com Docker Desktop mas sem sensores) e Git LFS, para os modelos treinados.

```bash
git clone https://github.com/VA-2026-2027/G6_va-percecao-traseira-atlascar2
cd G6_va-percecao-traseira-atlascar2
git lfs pull --include="modelos/*"
docker compose build
docker compose --profile simulado up                        # sem carro: câmara simulada
BAG=<pasta_em_data> docker compose --profile reproduzir up  # a partir de uma gravação
```

**No carro:**

```bash
# 1. antes de sair: esperar por "TUDO OK"
docker compose --profile sensor --profile gnss --profile lidar --profile verificar up
# 2. gravar a volta com todos os sensores, num só bag em data/
docker compose --profile sensor --profile gnss --profile lidar --profile gravar up
# 3. no fim: a gravação ficou completa?
python tools/verificar_gravacao.py data/g06_atlascar2_<data>_<hora>_<percurso>
```

- **Configuração:** está toda no `.env`: portas dos sensores, sensores esperados (`SENSORES`), modelo e posição da câmara e
  do LiDAR. A posição **muda sempre que os sensores se desmontam**: correr
  `python tools/calibrar_montagem.py data/bags_ros2/<bag>` e copiar as linhas que escreve.
- **Encoder e CAN** arrancam com o perfil `gnss` e são encontrados sozinhos, também com adaptadores USB. Se faltar algum,
  `docker compose logs encoder can` diz porquê.
- **Ver em direto:** juntar `--profile foxglove` e abrir `ws://localhost:8765` no Foxglove, ou `--profile rviz` em Linux.
- **Placa NVIDIA:** `docker compose -f compose.yaml -f compose.gpu.yaml ...`, com `MODELO=modelos/yolo11m.pt` e
  `IMGSZ=1280` no `.env`. Sem placa, ficam os valores que lá estão (`yolo11n.pt` e 640).
- **Windows** (PowerShell): antes dos comandos, `$env:COMPOSE_FILE = "compose.windows.yaml"`.

<details>
<summary>YOLO em TensorRT e profundidade da câmara (opcionais)</summary>

**TensorRT** (só NVIDIA; ainda não experimentado no carro): pôr `TENSORRT=1` no `.env` e compilar o modelo, uma vez em cada
computador. Depois, no `.env`, `MODELO=/data/tensorrt/yolo11m.engine` e `IMGSZ=1280`.

```bash
docker compose build
docker compose -f compose.yaml -f compose.gpu.yaml run --rm percecao \
  python3 -m percecao.acelerar /ws/projeto/modelos/yolo11m.pt --saida /data/tensorrt
```

**Profundidade da Astra Pro**, pelo driver da Orbbec:

```bash
docker compose --profile rgbd build camera_rgbd
docker compose --profile rgbd up camera_rgbd
```

</details>

## Aplicação sem ROS

O mesmo processamento corre em Windows ou Linux, com Python 3.12, sobre um vídeo ou um bag MCAP:

```bash
pip install ".[app]"
python -m percecao.gui                  # janela
python -m percecao data/<bag ou vídeo>  # linha de comandos (--help para as opções)
```

Cada análise fica em `resultados/`, com as tabelas (CSV), os gráficos, o mapa da volta e, se pedido, o vídeo anotado. No
leitor: **espaço** pausa, **A/D** recua e avança, **+/−** muda a velocidade, **V** vista de cima, **G** guias de
estacionamento, **M** mapa, **Q** sai.

## Tópicos principais

| Tópico | Tipo | Conteúdo |
|---|---|---|
| `/atlascar2/camera_tras/image_raw/compressed` | sensor_msgs/CompressedImage | imagem da câmara (entrada) |
| `/g04/classificacao`, `/g04/obstaculos` | std_msgs/String, sensor_msgs/PointCloud2 | objetos e obstáculos do LiDAR (entrada) |
| `/localizacao/eskf3d/odom`, `/can/steering_angle` | nav_msgs/Odometry, ackermann_msgs/AckermannDriveStamped | velocidade e rumo; ângulo das rodas (entrada) |
| `/g06/percecao/agentes` | va_percecao_msgs/Agentes | objetos: classe, distância, TTC, movimento |
| `/g06/percecao/pavimento` | va_percecao_msgs/Pavimento | linhas da faixa e marcas no chão |
| `/g06/percecao/seguranca` | va_percecao_msgs/EstadoSeguranca | veículo atrás, estado de cada lado, avisos |
| `/g06/percecao/manobras`, `/g06/trajetoria` | va_percecao_msgs/Manobras, nav_msgs/Path | trajetórias candidatas e a escolhida |
| `/g06/percecao/estacionamento` | va_percecao_msgs/Estacionamento | distâncias por setor, nível e trajeto previsto |
| `/g06/reacao/acao`, `/g06/reacao/aviso` | va_percecao_msgs/Acao, std_msgs/String | comandos e texto para o condutor |
| `/g06/grelha_local`, `/g06/caminho_local` | nav_msgs/OccupancyGrid, nav_msgs/Path | grelha atrás do carro (100 ocupado, 0 livre, −1 não visto) e caminho do A* |
| `/g06/visualizacao/imagem_anotada/compressed` | sensor_msgs/CompressedImage | imagem com tudo desenhado |

## Dados

As gravações têm vários GB e não estão no repositório: ficam em `data/`, no disco do grupo.

| Gravação | Conteúdo |
|---|---|
| `bags_ros2/g06_atlascar2_20261221_112741_percurso1/` | **volta de referência**, 21/12/2026: câmara, LiDAR e GNSS/INS, 11 min |
| `bags_ros2/g06_camtras_20261120_091854_volta/` | primeira volta, 20/11/2026: só a câmara, 23 min |

## Estrutura do repositório

| Pasta | Conteúdo |
|---|---|
| `percecao/` | o processamento e a aplicação sem ROS |
| `src/va_g06/` | nós ROS 2 da perceção, configuração, URDF do carro e testes |
| `src/va_percecao_msgs/` | mensagens |
| `src/lidar_traseiro/` | processamento do LiDAR ([origem](src/lidar_traseiro/README.md)) |
| `src/va_g07/`, `docker/g07/` | localização, CAN e encoder ([origem](src/va_g07/README.md)) |
| `src/va_planeamento/` | grelha local e A* da disciplina |
| `modelos/`, `treino/`, `va_datasets/` | modelos de sinais treinados, treino e dados |
| `tools/` | calibração, verificação das gravações, métricas e figuras |
| `compose*.yaml`, `Dockerfile*`, `.env` | serviços, imagens e configuração |

A cada push, o GitHub constrói a imagem, corre os testes e confirma que os nós arrancam e param.

## Limitações

- **Ainda não correu em direto com tudo ligado.** Em 21/12 o encoder e o CAN não enviaram dados e a perceção não arrancou no
  carro. As causas prováveis estão corrigidas no código, mas falta experimentar no carro.
- **A mudança de faixa completa está por validar:** a gravação não tem mudanças feitas de propósito, nem pisca. Está
  validado o estado de cada lado.
- **A câmara é traseira:** *esquerda livre* quer dizer que há faixa e que ninguém vem de trás. Não vê quem vem de frente.
- **O LiDAR engana-se com objetos parados:** a decoração de uma rotunda e umas grades passaram por veículos. O lado fica
  *ocupado* sem haver lá um carro. Também só vê o chão a partir de 2,2 m do para-choques.
- **Parado ou a andar precisa de cerca de 1 s** a ver o veículo inteiro, e só vale até 60 m. Um carro que arranca atrás de
  nós continua *parado* durante 1 a 2 s.
- **Reflexos na estrada molhada:** falharam três linhas de paragem ao lado de passadeiras meio apagadas, e uma junta do
  asfalto passou por linha da faixa.
- **O suporte da câmara tem folga:** rodou 2 a 3° durante a volta, o que piora as distâncias.
