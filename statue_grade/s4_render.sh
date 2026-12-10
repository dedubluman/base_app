#!/bin/bash
# Step 4: lossless graded intermediates (16-bit RGB, FFV1), maskedmerge composite, H.264 encode.
set -e
W=/tmp/claude-0/s/596377166730/scratchpad/work; O=/home/user/base_app/statue_grade/out
SRC=$W/source_copy.mov; MASK=$W/mask_final
TOGBR="scale=in_range=tv:in_color_matrix=bt709:out_range=pc,format=gbrp16le"
for n in bg statue; do
  [ -f $W/graded_$n.mkv ] || ffmpeg -v error -y -i $SRC -an -fps_mode passthrough -vf "$TOGBR,lut3d=file=$O/grade_$([ $n = bg ] && echo background || echo statue).cube:interp=tetrahedral" -c:v ffv1 -level 3 -pix_fmt gbrp16le $W/graded_$n.mkv
done
[ -f $W/mask.mkv ] || ffmpeg -v error -y -framerate 30000/1001 -i $MASK/%05d.png -c:v ffv1 -level 3 -pix_fmt gray $W/mask.mkv
# final: composite = base graded_bg, overlay graded_statue, mask; -> bt709 limited yuv420p; audio copied
ffmpeg -v error -y -i $W/graded_bg.mkv -i $W/graded_statue.mkv -i $W/mask.mkv -i $SRC -filter_complex \
 "[2:v]format=gbrp16le[m];[0:v][1:v][m]maskedmerge,scale=${OUTW:-1234}:${OUTH:-1080}:flags=lanczos:out_range=tv:out_color_matrix=bt709,format=yuv420p[v]" \
 -map "[v]" -map 3:a? -c:v libx264 -crf 18 -preset slow -colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv -c:a copy -movflags +faststart $O/graded_video_1080p.mp4
ffprobe -v error -show_entries stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_frames,color_space,color_transfer,color_primaries -of default=nw=1 $O/graded_video_1080p.mp4
