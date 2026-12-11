# Um agente detetado pela camara traseira (um por caixa).
string VEICULO="veiculo"
string DUAS_RODAS="duas_rodas"
string PEAO="peao"
string SINAL="sinal"

string categoria          # veiculo | duas_rodas | peao | sinal
string classe             # carro, camiao, mota, bicicleta, peao, STOP, limite 50, ...
int32 id                  # ID do rastreio (ByteTrack); -1 se nao houver
float32 confianca

# caixa na imagem (pixeis): canto superior esquerdo + tamanho
float32 x
float32 y
float32 largura
float32 altura

# posicao no chao, no referencial camera_tras_link (x para tras do carro, y para a
# esquerda da IMAGEM), estimada pelo modelo monocular de chao plano. NaN se desconhecida.
# (o header traz o frame da imagem: camera_tras_optical_frame)
float32 distancia         # m
float32 lateral           # m
string faixa              # nossa | esquerda | direita | fora   (lado do CARRO); "" se desconhecida
string fonte_distancia    # camara (monocular) | lidar (G04, associado a esta caixa) | ""
int8 confirmado_lidar     # 1 = o LiDAR ve-o; 0 = no alcance do LiDAR e nao o ve; -1 = fora do alcance / sem LiDAR
bool cortada              # a caixa sai por baixo da imagem (esta ainda mais perto)

float32 ttc               # tempo ate a colisao (s); +inf se nao se aproxima
float32 vel_aproximacao   # m/s (>0 = a aproximar-se); NaN se desconhecida
# movimento proprio, com a velocidade do carro: parado | segue (no nosso sentido) |
# contrario (sentido oposto); "" se ainda nao se sabe
string movimento
