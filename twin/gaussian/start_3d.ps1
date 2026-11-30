# Startar 3D-ansiktsservern (gs_server.py) i WSL på port 8793, ca 2 min att starta.
# Webbservern använder den när den startas med TWIN_FACE_URL=http://127.0.0.1:8793 (se twin/app/README.md).
# Modellen och datan ligger i WSL: /root/tvilling/gaussian/TalkingGaussian/{data,output}/robin (tränad med run.sh).
$src = "/mnt/c/Users/$env:USERNAME/Documents/robin/twin/gaussian/gs_server.py"
wsl -d Ubuntu-24.04 -u root -- bash -c "source /root/miniforge3/etc/profile.d/conda.sh && conda activate twin-gs && tr -d '\r' < $src > /root/tvilling/gaussian/gs_server.py && cd /root/tvilling/gaussian/TalkingGaussian && python -u ../gs_server.py"
