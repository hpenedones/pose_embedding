require 'sketchup.rb'

class NorbView
	attr_accessor :distance, :azimuth, :elevation, :width, :height

	def initialize()
		model = Sketchup.active_model
		bbox = model.bounds
		size = [bbox.depth, bbox.width, bbox.height].max
		applyScaling(15 / size)

		bbox = model.bounds
    @target = Geom::Point3d.new(bbox.center)

		@elevation = 0
		@azimuth = 0
		@distance = 40
		
		@width = 1000
		@height = 1000

		view = Sketchup.active_model.active_view
		view.camera.perspective = true
		view.camera.focal_length = 16 
	end

	def applyScaling(s)
		 entities = Sketchup.active_model.entities
		 transform = Geom::Transformation.scaling(s)
		 ent = []
		 entities.each{ |x| ent.push(x)}
		 entities.transform_entities(transform, ent)
#		 definition = Sketchup.active_model.definitions[0]
#		 transformation = Geom::Transformation.new([0,0,0])
#		 componentinstance = entities.add_instance(definition, transformation)
#		 new_transformation = Geom::Transformation.scaling(s)
#		 componentinstance.transform! new_transformation
	end

	def setView()
		az_rad = @azimuth * Math::PI / 180
		el_rad = @elevation * Math::PI / 180

		eye = Geom::Point3d.new()
		eye.x = @target.x + @distance * Math::cos(el_rad) * Math::cos(az_rad)
		eye.y = @target.y + @distance * Math::cos(el_rad) * Math::sin(az_rad)
		eye.z = @target.z + @distance * Math::sin(el_rad)

		up = Geom::Vector3d.new()
    up.x = -Math::sin(el_rad) * Math::cos(az_rad)
    up.y = -Math::sin(el_rad) * Math::sin(az_rad)
    up.z = Math::cos(el_rad)

		view = Sketchup.active_model.active_view 	
		view.camera.set(eye, @target, up)
		view.show_frame
	end

	def saveView(destfile)
		view = Sketchup.active_model.active_view
		key = {:filename => destfile, :width => @width, :height => @height, :transparent => true}
		view.write_image(key)
	end
end
