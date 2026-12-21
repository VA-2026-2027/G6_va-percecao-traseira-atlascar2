# Assistente de estacionamento em marcha-atras (camara + nuvem de obstaculos do LiDAR do G04).
# Distancias medidas a partir do para-choques traseiro; pontos no base_link (x frente, y esquerda).
string LIVRE="livre"
string VERDE="verde"
string AMARELO="amarelo"
string VERMELHO="vermelho"
std_msgs/Header header        # frame base_link, instante da imagem

bool ativo                    # liga-se sozinho quando o carro anda para tras
string nivel                  # livre | verde | amarelo | vermelho (o pior dos setores e do toque)
float32 distancia_minima      # m ao obstaculo mais perto atras (NaN = nada)
float32 distancia_toque       # m que o carro anda ate tocar, no trajeto previsto (NaN = nada)
bool toque_estimado           # o obstaculo do toque ja saiu da imagem (vem da memoria)
float32 periodo_bip           # s entre bips; 0 = continuo; NaN = calado

# setores: 0 = esquerda, 1 = centro, 2 = direita (lado do CARRO)
float32[3] distancia_setor    # m (NaN = nada)
string[3] nivel_setor
bool[3] setor_estimado

float32 direcao               # rad, angulo das rodas da frente usado no trajeto (+ = esquerda)
string fonte_direcao          # can (G7) | ins (rotacao do rumo do G7) | camara (rotacao vista pela camara) | ""
string[] fontes               # de onde vem os obstaculos: camara, lidar
float32 x_para_choques        # m (base_link)
float32 largura               # m (largura do carro)

geometry_msgs/Point[] borda_esquerda   # trajeto previsto das duas bordas do carro
geometry_msgs/Point[] borda_direita
geometry_msgs/Point[] obstaculos       # pontos em memoria; z = 1 se ja fora da imagem
