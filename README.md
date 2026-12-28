# 3d_tracking_4sims

Headtracker para simuladores de corrida. Usa uma webcam comum, ou o celular como
webcam, e move a câmera do jogo quando você vira, levanta ou inclina a cabeça.

Fala direto com os jogos que têm suporte a TrackIR, sem precisar do OpenTrack.

## Abrir

**Com o executável, sem instalar o Python**

1. Baixe o [headtracker4sims.zip](https://github.com/lucas-zillmer/3d_tracking_4sims/releases/latest/download/headtracker4sims.zip)
   da versão mais recente e extraia tudo para uma pasta.
2. Abra o `headtracker4sims.exe`. Ele não tem assinatura digital, então o Windows
   pode mostrar um aviso na primeira vez.

**Com o Python 3.10 ou mais novo, 64 bits**

1. Extraia o zip inteiro para uma pasta, ou clone o repositório.
2. Abra o `iniciar.bat` com dois cliques. Na primeira vez ele baixa cerca de 120 MB
   e instala tudo numa pasta `.venv`. Depois disso, abre direto.

## Usar

1. Feche o OpenTrack, se estiver aberto. Os dois escrevem no mesmo lugar.
2. Abra o headtracker e olhe para a tela por um segundo, até centralizar.
3. Abra o jogo. A janela mostra "Jogo conectado" quando ele encontra o headtracker.

O headtracker precisa estar aberto antes do jogo.

| Tecla | O que faz |
|---|---|
| Scroll Lock | Centraliza, mesmo com o jogo em foco |
| C | Centraliza, com a janela do headtracker em foco |
| N | Passa para a próxima câmera e guarda a escolha |
| Q | Sai |

## Ajustar

Tudo fica no `config.ini`, com a explicação de cada item. Os casos mais comuns:

| O que acontece | O que mudar |
|---|---|
| A câmera do jogo treme | Aumente `suavizacao` |
| A câmera parece lenta | Diminua `suavizacao` |
| A visão vira pouco ou demais | Mude `yaw`, `pitch` ou `roll` |
| Vira para o lado errado | Troque o sinal de `yaw` e `roll`. Acontece quando o aplicativo da câmera espelha a imagem |

Luz de frente para o rosto ajuda bastante: no escuro a webcam captura menos
quadros por segundo.

## Usar com o OpenTrack

No `config.ini`, coloque `modo = udp`. No OpenTrack, escolha a entrada
"UDP over network" na porta 4242. Para enviar a outro PC da rede, coloque o
endereço dele em `udp_ip`.

## Arquivos

| Arquivo | Função |
|---|---|
| `iniciar.bat` | Instala o que falta e abre o programa com o Python |
| `head_tracking_pose.py` | Programa principal: câmera, janela e teclas |
| `face.py` | Encontra o rosto e calcula a pose da cabeça |
| `filters.py` | Suavização, ganho e perda do rosto |
| `outputs.py` | Saída para o jogo ou para o OpenTrack |
| `bin/NPClient64.dll` | Biblioteca que o jogo carrega para ler a pose |
| `.github/workflows/executavel.yml` | Automação do GitHub que monta o executável |
| `.github/workflows/publicar.yml` | Automação do GitHub que publica uma versão em Releases |

## Créditos

- `bin/NPClient64.dll` vem do [OpenTrack](https://github.com/opentrack/opentrack) e do
  [linuxtrack](https://github.com/uglyDwarf/linuxtrack), sob licença MIT. Detalhes em `bin/LICENSE-NPClient.txt`.
- Detecção de rosto e modelo de rosto médio: [MediaPipe](https://github.com/google-ai-edge/mediapipe), Apache 2.0.

TrackIR é marca da NaturalPoint, que não tem relação com este projeto.
