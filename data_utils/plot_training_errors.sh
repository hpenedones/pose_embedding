
data_file=$1
output_img=$2



echo "set terminal png" 				> 	$output_img.gnu
echo "set output '"$output_img"'" 		>>  $output_img.gnu

#echo "set yrange [0:.5]"				>>  $output_img.gnu
echo "plot '"$data_file"' u 4 w l t 'training loss', '"$data_file"' u 5 w l t 'validation loss'" >> $output_img.gnu


gnuplot  $output_img.gnu
rm $output_img.gnu
