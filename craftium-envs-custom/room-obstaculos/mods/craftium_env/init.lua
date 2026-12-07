-- RoomObstaculos (rl-navigation): Room de Craftium con un muro bajo entre la zona
-- donde aparece el agente y la del objetivo, con una abertura en cada extremo.
--
-- Base: craftium-envs/room/mods/craftium_env/init.lua de la revisión fijada en
-- config.py. rl_navigation.custom_envs copia Room completo y reemplaza solo este archivo.
-- Se conservan, porque rl_navigation.environments.GoalInfo los necesita: el mod en la
-- carpeta craftium_env, la variable global target_pos, la función reset_environment,
-- set_reward(-1.0) por paso, la terminación con distancia² < 5 y la semilla fixed_map_seed.
--
-- Cambios respecto de Room:
--   * build_wall() pone un muro de 1 bloque de alto (el agente no puede saltar y solo
--     sube escalones de 0,6, pero ve el objetivo por encima);
--   * el agente aparece en z -15,2 a -11,5 y el objetivo en z -8,0 a -0,8, para que
--     ninguno quede dentro del muro ni lo bastante cerca para terminar a través de él.
--
-- Vista en planta (x hacia la derecha, z hacia arriba):
--
--   z=-0.8   ____________________
--           |      objetivo      |   z -8.0 .. -0.8
--   z=-10   |  ################  |   muro: nodos z=-10, y=6, x=-11..2
--           |      agente        |   aberturas: x=-13..-12 y x=3..4 (2 bloques cada una)
--   z=-24.2 |____________________|   agente: z -15.2 .. -11.5
--          x=-13.2            x=4.2
--
-- El shaping por distancia euclidiana empuja al agente hacia el muro cuando el objetivo
-- está al otro lado: para llegar tiene que alejarse primero hacia una abertura.

-- Set the random seed
if minetest.settings:has("fixed_map_seed") then
	math.randomseed(minetest.settings:get("fixed_map_seed"))
end

function rand(lower, greater)
	return lower + math.random()  * (greater - lower);
end

voxel_radius = {
	x = minetest.settings:get("voxel_obs_rx"),
	y = minetest.settings:get("voxel_obs_ry"),
	z = minetest.settings:get("voxel_obs_rz")
}

-- Muro (coordenadas de nodo): el piso de Room está en y=5 y el objetivo en y=6.
WALL_NODE = "default:obsidian"
WALL_Z = -10
WALL_Y = 6
WALL_X_MIN = -11
WALL_X_MAX = 2

build_wall = function()
	for x = WALL_X_MIN, WALL_X_MAX do
		minetest.set_node({x = x, y = WALL_Y, z = WALL_Z}, { name = WALL_NODE })
	end
end

reset_environment = function()
	local player = minetest.get_connected_players()[1]

	-- El muro se repone en cada reset por si el mapa no lo conservó.
	build_wall()

	-- Place the player in a random position inside the room, below the wall
	player:set_pos({x = rand(-13.2, 4.2), z = rand(-15.2, -11.5), y = 6 })

	-- Remove the previously spawned block (if any)
	if target_pos ~= nil then
		minetest.remove_node(target_pos)
	end

	--- Spawn the target block beyond the wall in a random position
	target_pos = {x = rand(-13.2, 4.2), z = rand(-8.0, -0.8), y = 5.5 }

	minetest.set_node(target_pos, { name = "default:coral_orange" })

	-- Disable HUD elements
	player:hud_set_flags({
		hotbar = false,
		crosshair = false,
		healthbar = false,
	})
end

-- Executed when the player joins the game
minetest.register_on_joinplayer(function(player, _last_login)
	reset_environment()
end)

minetest.register_globalstep(function(dtime)
	-- set timeofday to midday
	minetest.set_timeofday(0.5)

	-- get the first connected player
	local player = minetest.get_connected_players()[1]

	-- if the player is not connected end here
	if player == nil then
		return nil
	end

	-- Reset the environment if requested by the python interface
	if get_soft_reset() == 1 then
		reset_environment()
		reset_termination()
	end

	-- if the player is connected:

	-- get the position of the player and compute its
	-- distance to he target
	local player_pos = player:get_pos()
	if minetest.settings:get("voxel_obs") then
		local voxel_data, voxel_light_data, voxel_param2_data = voxel_api:get_voxel_data(player_pos, voxel_radius)
		set_voxel_data(voxel_data)
		set_voxel_light_data(voxel_light_data)
		set_voxel_param2_data(voxel_param2_data)
	end

	local distance = math.pow(target_pos.x-player_pos.x, 2) +
		math.pow(target_pos.z-player_pos.z, 2)

	-- the reward at each timestep is -1
	set_reward(-1.0)

	-- terminate the episode if the distance to the target is
	-- less than a threshold
	if distance < 5.0 then
		set_termination()
	end
end)
