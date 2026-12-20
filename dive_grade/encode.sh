#!/usr/bin/env bash
# single lossy encode: H.264 High, 1080x1920, 30 fps, CRF 16, slow, yuv420p, bt709 tags, faststart, no audio
set -euo pipefail
W=/home/user/base_app/work; OUT=${1:-/home/user/base_app/output/dive_graded_vertical.mp4}; mkdir -p "$(dirname "$OUT")"
ffmpeg -v error -y -framerate 30 -i $W/${FRAMES:-frames_G3}/%04d.png -an \
  -vf "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int+bicubic,format=yuv420p" \
  -c:v libx264 -profile:v high -level 4.1 -preset slow -crf 16 -pix_fmt yuv420p -r 30 \
  -x264-params "aq-mode=3:aq-strength=1.0:deblock=-1,-1:colorprim=bt709:transfer=bt709:colormatrix=bt709:range=tv" \
  -colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv -movflags +faststart "$OUT"
ffprobe -v error -show_entries stream=codec_name,profile,width,height,r_frame_rate,pix_fmt,color_space,color_primaries,color_transfer,color_range,nb_frames,duration,bit_rate -show_entries format=duration,size -of default=nw=1 "$OUT"
