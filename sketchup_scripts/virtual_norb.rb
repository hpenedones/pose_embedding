require 'sketchup.rb'
require 'ftools.rb'
require 'norb_view.rb'

dir = "/Users/dgrangier/Desktop/skp/"
modelfile = dir + 'Deco/275ae350bed8f38470a43c2d978e502e.skp'
outputdir = dir + 'Deco_rendered/'
stylefile_w = dir + 'Whitish.style'

# load model
status = Sketchup.open_file modelfile

# load style
styles = Sketchup.active_model.styles
styles.add_style(stylefile_w, false)

# create output directory
#File.makedirs(outputdir)

# target
v = NorbView.new
#v.width, v.height = 288, 288
styles.selected_style = styles["Whitish"]

0.step(359, 20) { |v.azimuth|
	0.step(90, 5) { |v.elevation| 
		v.setView()
		out = format("%s/az_%03d_el_%03d.png", outputdir, v.azimuth, v.elevation)
		v.saveView(out)
	}
}

# close sketchup
Process.kill("KILL",Process.pid)
