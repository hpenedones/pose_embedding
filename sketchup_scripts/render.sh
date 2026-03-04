#!/bin/sh

input=$1
output="/Users/dgrangier/Desktop/skp/household_items/rendered/"

sketchup="open -W -a SketchUp"
sketchup_plugin=~/sketchup_virtual_norb.rb
render_rb_script="/Users/dgrangier/Desktop/skp/sketchup_plugins_ml12/virtual_norb.rb"

for skp_file in $(cat $input); do
	model_dir=$(echo $skp_file | sed -e 's/\.skp//g')
	model_script=$sketchup_plugin
	mkdir -p $model_dir
	chmod a+rwx $model_dir
	awk ' {S = $0}
        /^modelfile =/ {S = "modelfile = \"'$skp_file'\""}
				/^outputdir =/ {S = "outputdir = \"'$model_dir'\""}
				{print S} ' \
        $render_rb_script > $sketchup_plugin 
	$sketchup	
	find $model_dir -name '*.png' | xargs -n 1 -I xxx convert -crop 240x240+380+380 xxx xxx
done
echo > $sketchup_plugin
