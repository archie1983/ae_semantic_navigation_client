import zmq, glob, re, random
import numpy as np
import time, cv2, os
from PIL import Image
from scene_navigator import SceneNavigator
from ai2_thor_model_training import index_to_action
from ae_llm_navigation_decisions import RoomType
from collections import Counter
from enum import Enum
from collections import deque, defaultdict
from scipy.signal import find_peaks

class ActionGenerator:
    def __init__(self, dreamer_socket):
        self._cur_obs = dict(
            pov = None,
            is_first = False,
            is_last = False,
            module = "snp",
            cmd = "genact"
        )
        self.socket = dreamer_socket
        self.image_receiver = None
        self.snp_reset_procedure = None
        self.reset()
        self.handshake_received = False
        self.last_image_large = None
        self.img_cnt = 0

        # Sometimes we will need to interrupt the SNP and send a reset signal to DreamerV3 model. The reset condition
        # might persist, but we don't want to keep sending the reset signals. This variable will help with that.
        self.steps_after_reset = 0

        # Let's keep track of all the actions that we took before reset
        self.actions_taken = []

    def reset(self):
        self._cur_obs["is_first"] = True
        self._cur_obs["is_last"] = False
        self.steps_after_reset = 0
        self.actions_taken = []
        if self.snp_reset_procedure is not None:
            self.snp_reset_procedure()

    def stop_received(self):
        self._cur_obs["is_first"] = False
        self._cur_obs["is_last"] = True

    def normal_op(self):
        self._cur_obs["is_first"] = False
        self._cur_obs["is_last"] = False

    def handshake(self):
        if (not self.handshake_received):
            print(f"Client sending handshake...")
            self.socket.send_pyobj({'module': 'snp', 'cmd': 'handshake'})
            #data = self.socket.recv_pyobj()  # This BLOCKS until a request arrives
            # we want it to block here until client has connected and only then to continue on and start receiving observations

            #if (data['module'] == 'snp' and data['cmd'] == 'handshake2'):
            #    print("Handshake reply received. Now action should follow from Jetson.")

            print("Handshake sent. Now action should follow from Jetson.")
            response = self.socket.recv_pyobj()
            print("AE: rsp: ", response)
            self.reset()
        self.handshake_received = True

    def set_image_receiver(self, image_receiver):
        """
        This provides a way to gleam at the images received
        :param image_receiver:
        :return:
        """
        self.image_receiver = image_receiver

    def set_client_procedure_for_snp_reset(self, snp_reset_procedure):
        self.snp_reset_procedure = snp_reset_procedure

    def __call__(self, ai2_thor_image):
        self.handshake()

        bboxes_to_cover = None
        # Create a working copy so we don't permanently alter the simulation telemetry frame
        processed_image = ai2_thor_image.copy()

        # preparing 2 size images: 64x64 for DreamerV3 models and 600x600 or 640x640 whatever AI2-Thor launcher
        # is configured with for YOLO models.
        rgb_img_large = cv2.cvtColor(ai2_thor_image, cv2.COLOR_BGR2RGB)
        pil_image_large = Image.fromarray(rgb_img_large)

        if self.image_receiver is not None:
            img_receiver_info = self.image_receiver(pil_image_large)
            if img_receiver_info is not None and "vpr_info" in img_receiver_info.keys():
                bboxes_to_cover, full_cover = img_receiver_info['vpr_info']
            else:
                bboxes_to_cover = None
                full_cover = None

            if img_receiver_info is not None and "special_cmd" in img_receiver_info.keys():
                special_cmd = img_receiver_info['special_cmd']
                print("SPECIAL CMD RECEIVED: ", special_cmd)
            else:
                special_cmd = None

            if img_receiver_info is not None and "extra_obs" in img_receiver_info.keys():
                extra_obs = img_receiver_info['extra_obs']
                #print("EXTRA OBS RECEIVED: ", extra_obs)
            else:
                extra_obs = None

            self.last_image_large = pil_image_large

        # If we got back bbox_to_cover then we need to ablate that in the image before passing back to the SNP
        if bboxes_to_cover is not None and len(bboxes_to_cover) > 0:
            # if full cover of image is not required, then just paint over the doors
            if not full_cover:
                for bbox_to_cover in bboxes_to_cover:
                    print("AE: painting DOOR only bbox_to_cover: ", bbox_to_cover, " shape: ", processed_image.shape)
                    # bbox expected format: [xmin, ymin, xmax, ymax]
                    xmin, ymin, xmax, ymax = map(int, bbox_to_cover)
                    # Paint a solid neutral grey polygon (128, 128, 128) over the door
                    cv2.rectangle(
                        processed_image,
                        (xmin, ymin),
                        (xmax, ymax),
                        (128, 128, 128),
                        thickness=-1  # -1 fills the interior entirely
                    )
            else: # otherwise blank out all
                print("AE: painting BLOCKING bbox_to_cover: ", bboxes_to_cover, " shape: ", processed_image.shape)
                cv2.rectangle(
                    processed_image,
                    (0, 0),
                    (600, 600),
                    (128, 128, 128),
                    thickness=-1  # -1 fills the interior entirely
                )

            # Resize to 64 x 64
            img_64x64 = cv2.resize(
                processed_image,
                (64, 64),
                interpolation=cv2.INTER_LANCZOS4  # High quality
            )

            # if we have a bbox to cover and we've already ran for at least 10 steps, then reset SNP (not interrupt)
            if self.steps_after_reset >= 30:
                self.reset()
        else:
            # Resize to 64 x 64
            img_64x64 = cv2.resize(
                ai2_thor_image,
                (64, 64),
                interpolation=cv2.INTER_LANCZOS4  # High quality
            )

        # # Don't paint over the door anymore, we'll ignore the command instead
        # # Resize to 64 x 64
        # img_64x64 = cv2.resize(
        #     ai2_thor_image,
        #     (64, 64),
        #     interpolation=cv2.INTER_LANCZOS4  # High quality
        # )

        rgb_img_64x64 = cv2.cvtColor(img_64x64, cv2.COLOR_BGR2RGB)
        pil_image_64x64 = Image.fromarray(rgb_img_64x64)

        if bboxes_to_cover is not None and len(bboxes_to_cover) > 0:
            ## debug
            path_id = "masked_doors"
            os.makedirs(path_id, exist_ok=True)
            self.img_cnt += 1
            cv2.imwrite(os.path.join(path_id, str(self.img_cnt) + ".png"), rgb_img_64x64)
            ## /debug

        # image received, it now needs to be sent to a Dreamer model running on Jetson,
        # which will return an action. The action will then have to be returned from here
        # so that it can be executed in the simulation.
        #print(pil_image)
        img_array = np.stack([pil_image_64x64], axis=0)

        self._cur_obs["pov"] = {
            'shape': img_array.shape,
            'dtype': str(img_array.dtype),
            'bytes': img_array.tobytes(),
        }

        # if we have extra observation fields to add, then doing that here
        if extra_obs is not None:
            self._cur_obs.update(extra_obs)

        # Send request
        self.socket.send_pyobj(self._cur_obs)

        # Wait for response (this BLOCKS until Jetson replies)
        try:
            response = self.socket.recv_pyobj()
            self.steps_after_reset += 1
        except zmq.ZMQError as e:
            print(f"Error receiving response: {e}")
            response = None

        # # Instead of painting over the doors and resetting, let's just ignore the command
        # if bboxes_to_cover is not None and len(bboxes_to_cover) > 0:
        #     next_move_str = "PAUSE"
        #     self.reset()
        # else:
        #     next_move_str = index_to_action(response['action_bits']['action']) # <- this needs to talk to Jetson over ZMQ and pass it the image
        # if we've recently reset, then do nothing for 5 steps to avoid sporadic movement.
        if self.steps_after_reset <= 15:
            next_move_str = "PAUSE"
            #print("AE: PAUSING AFTER RESET")
        elif special_cmd is not None:
            next_move_str = special_cmd
        else:
            next_move_str = index_to_action(response['action_bits']['action'])  # <- this needs to talk to Jetson over ZMQ and pass it the image

        #next_move_str = index_to_action(response['action_bits']['action'])  # <- this needs to talk to Jetson over ZMQ and pass it the image
        self.actions_taken.append(next_move_str)
        #print("ACT: ", next_move_str)
        # along with the rest of the observation.
        # next_move_str has to be returned from Dreamer running on Jetson and then if it is STOP, then we need to prepare
        # a observation with is_last = True. If however this is the very first image after loading a scene, then we
        # need to set is_first = True.

        #print("AE AG : .socket = ", self.socket, " @@ response = ", response)
        if next_move_str == "STOP":
            self.stop_received()
        elif response['action_bits']['reset']:
            self.reset()
        else:
            self.normal_op()

        return next_move_str

class RandomRotationActionGen(ActionGenerator):
    '''
    A very simple action generator- it just generates a series of rotations to change the FPV of the agent to a random direction
    and then unloads the generated actions one by one when called.
    '''
    def __init__(self):
        self.regen_actions()

    def regen_actions(self):
        # which direction
        rotate_direction = bool(random.randint(0, 1))
        # how many steps (1 step = 45 degrees)
        step_cnt = random.randint(1, 4)
        self.actions = ['RotateRight' if rotate_direction else 'RotateLeft' for i in range(step_cnt)]
        self.actions_taken = self.actions

    def __call__(self, ai2_thor_image):
        if self.actions:
            next_move_str = self.actions.pop(0) # here we just extract commands that we generated earlier
        else:
            next_move_str = "STOP"
        return next_move_str

    # Overriding unused functions to do nothing
    def reset(self): pass
    def stop_received(self): pass
    def normal_op(self): pass
    def handshake(self): pass
    def set_image_receiver(self, image_receiver): pass

class SNPType(Enum):
    NONE = 0
    ROOM_CENTRE_FINDER = 1
    DOOR_FINDER = 2
    PERIMETER_WALKER = 3
    DIRECTED_DOOR_FINDER = 4
    STRAIGHT_WALKER = 5
    RANDOM_ROTATOR = 6

    def short_code(self):
        if self is SNPType.ROOM_CENTRE_FINDER:
            return "RC"
        elif self is SNPType.DOOR_FINDER:
            return "DR"
        elif self is SNPType.PERIMETER_WALKER:
            return "PER"
        elif self is SNPType.DIRECTED_DOOR_FINDER:
            return "DDR"
        elif self is SNPType.STRAIGHT_WALKER:
            return "SW"
        return NotImplemented

class SemanticNavigationClient:
    LLM_PORT = 5555
    DR_NAV_PORT = 5556 # door finder
    RC_NAV_PORT = 5557 # room centre finder
    PER_NAV_PORT = 5558 # perimeter walker
    DDR_NAV_PORT = 5559 # directed door finder
    SW_NAV_PORT = 5560
    # Images for VPR (Visual Place Recognition)
    IMGS_TO_KEEP = 100
    IMGS_TO_EMBED = 10
    IMG_HISTORY_FOR_IMM_VPR = 40 # how long in the past to look if we want to store immediate door transition (we're close to the door).
    IMG_HISTORY_FOR_EARLY_VPR = 60 # ditto, but for early VPR (when we're only approaching)
    DEBUG = False

    def __init__(self, jetson_ip, habitat_id = 78):
        self.context = zmq.Context()
        # # LLM container
        self.llm_socket = self.context.socket(zmq.REQ)  # REQuest socket
        self.llm_socket.connect(f"tcp://{jetson_ip}:{self.LLM_PORT}")
        print(f"Connected to Jetson LLM container at {jetson_ip}:{self.LLM_PORT}")
        #
        # Door navigation container
        self.dr_socket = self.context.socket(zmq.REQ)  # REQuest socket
        self.dr_socket.connect(f"tcp://{jetson_ip}:{self.DR_NAV_PORT}")
        print(f"Connected to Jetson Door navigation container at {jetson_ip}:{self.DR_NAV_PORT}")

        # Room centre navigation container
        self.rc_socket = self.context.socket(zmq.REQ)  # REQuest socket
        self.rc_socket.connect(f"tcp://{jetson_ip}:{self.RC_NAV_PORT}")
        print(f"Connected to Jetson RoomCentre navigation container at {jetson_ip}:{self.RC_NAV_PORT}")

        # Perimeter navigation container
        self.per_socket = self.context.socket(zmq.REQ)  # REQuest socket
        self.per_socket.connect(f"tcp://{jetson_ip}:{self.PER_NAV_PORT}")
        print(f"Connected to Jetson PerimeterWalker navigation container at {jetson_ip}:{self.PER_NAV_PORT}")

        self.ddr_socket = self.context.socket(zmq.REQ)  # REQuest socket
        self.ddr_socket.connect(f"tcp://{jetson_ip}:{self.DDR_NAV_PORT}")
        print(f"Connected to Jetson DirectedDoor navigation container at {jetson_ip}:{self.DDR_NAV_PORT}")

        self.sw_socket = self.context.socket(zmq.REQ)  # REQuest socket
        self.sw_socket.connect(f"tcp://{jetson_ip}:{self.SW_NAV_PORT}")
        print(f"Connected to Jetson StraightWalker navigation container at {jetson_ip}:{self.SW_NAV_PORT}")

        # Local AI2-Thor simulation and action generators that talk to Dreamer models on Jetson:
        self.rc_action_gen = ActionGenerator(self.rc_socket)
        self.dr_action_gen = ActionGenerator(self.dr_socket)
        self.per_action_gen = ActionGenerator(self.per_socket)
        self.ddr_action_gen = ActionGenerator(self.ddr_socket)
        self.sw_action_gen = ActionGenerator(self.sw_socket)
        self.rr_action_gen = RandomRotationActionGen()
        self.current_active_action_gen = None
        self.scene_navigator = SceneNavigator(self.rc_action_gen)

        # load a certain habitat
        self.scene_navigator.open_habitat(habitat_id)
        self.scene_navigator.generate_placements()
        self.scene_navigator.load_next_placement()

        # keeping track of the current room
        self.reset_seen_objs()
        self.reset_open_door_incidence()
        self.reset_last_pics()
        self.reset_last_room_type_identifations()
        self.reset_doors_in_current_transition_run()
        self.reset_door_transition_pics()
        self.reset_anchor_ids()

        self.common_objs = {'OPENDOOR', 'CLOSEDDOOR', 'FLOOR'}
        self.current_room_type = RoomType.NOT_KNOWN
        self.prev_room_type = RoomType.NOT_KNOWN
        # We will want to keep the last room type detected during DR SNP so that we know what room we came from
        # immediately when we start the new SNP (PER or RC) - regardless if we have processed a room transition yet
        # (detected a new room type) or not. We can't rely on self.current_room_type or self.prev_room_type because they
        # are one set at the very end of DR SNP and change to a potentially new set a few steps after the new SNP has
        # started, but we don't know at what point we will need to query door pics and determine whether it leads back
        # to the previous room or not.
        self.last_dr_SNP_confirmed_room = RoomType.NOT_KNOWN
        self.objects_by_room = dict()
        self.doors_in_current_room = dict()
        self.reset_observed_door_bboxes()

        self.current_active_SNP = SNPType.NONE
        # A queue to hold pending remedy functions
        self.remedy_commands = deque()
        self.main_commands = deque()

        self.door_transitions_stored = 0
        self.dir_doors_stored = 0
        self.anchor_points_stored = 0
        # when we start, we will start with RC SNP and we can assume that transition has happened - namely
        # from NOT_CLASSIFIED to whatever we are going to classify first.
        self.transition_likely_happened = True
        self.per_SNP_broke_out_of_loop = False

    def reset_observed_door_bboxes(self):
        self.observed_door_bboxes = {'nones': 0, 'door_bboxes': []}

    def reset_seen_objs(self):
        self.objs_in_current_room = set()

    def reset_open_door_incidence(self):
        self.open_door_incidence_last10 = []

    def reset_last_pics(self):
        self.fpv_images_last_x = []

    def reset_anchor_ids(self):
        # TODO: Do we want a hierarchical structure here (perhaps a tree?) to store anchor IDs of nested rooms? Then
        #  we would only want to reset leaves here and continue with the higher up room's anchors.
        self.anchor_ids = dict()
        self.prev_anchor_id = None

    def register_anchor_id(self, anchor_id):
        """
        If we've spotted an anchor point in PER SNP, then register it here by counting how many times we've seen it
        :return:
        """
        # we want to avoid a situation where the same anchor view is being triggered repeatedly by just walking
        # toward some door. If the same ID was triggered as last time, then ignore and don't increase the incidence.
        if self.prev_anchor_id == anchor_id: return

        if anchor_id in self.anchor_ids.keys():
            self.anchor_ids[anchor_id] += 1
        else:
            self.anchor_ids[anchor_id] = 1
        self.prev_anchor_id = anchor_id

    def reset_door_transition_pics(self):
        self.door_pics = []
        self.bboxes = []
        self.whole_transition_pics = []
        self.transition_likely_happened = False

    def reset_doors_in_current_transition_run(self):
        self.doors_in_current_transition_run = dict()

    def prepare_for_PER_SNP(self):
        self.doors_in_current_room = dict()
        self.per_SNP_broke_out_of_loop = False

    def detect_passing_through_door(self, new_bboxes):
        """
        Analyze sequential door bbox inputs and try to predict a passing through a door.
        :return:
        """
        STEPS_TO_LOOK_AT = 5
        passover_detected = False
        if new_bboxes is None:
            # no door bboxes observed in the image, maybe we entered the new room or maybe we're doing 360 degree turn
            # before the door or maybe we went further past the door.
            self.observed_door_bboxes['nones'] += 1
            if self.observed_door_bboxes['nones'] > 4:
                #print("PASSOVER DETECTION RESET")
                self.reset_observed_door_bboxes()
        else:
            # we have at least one new bbox. Let's see how it tallies with the bboxes that we already have
            for bbox in new_bboxes:
                _, _, _, metrics = self.check_door_proximity(bbox)
                occ_ratio = metrics['occupancy_ratio']
                center_offset = metrics['normalized_offset']
                center_offset_pixels = metrics['pixel_offset']

                # self.observed_door_bboxes['door_bboxes'] and self.observed_door_bboxes['nones']
                # we will use self.observed_door_bboxes['door_bboxes'] collection for keeping track of bbox metrics and
                # analyzing new information. self.observed_door_bboxes['door_bboxes'] is a list of lists where each
                # list represents one branch of bboxes (because we might have more than 1 bbox in an image) or in other
                # words each branch represents one door. self.observed_door_bboxes['nones'] is a counter of how many
                # None inputs we have received. If it's been more than 5, we may want to re-initialize because
                # obviously we are no longer near a door.
                #
                # 1) Offset must be small to pass through. If it's big, then we're only passing by
                # 2) Occ must be raising to something like 91-94% or more before it starts dropping and ends with nones
                # 3) When occ starts dropping, offset can get large, it doesn't matter anymore
                #
                # We want to see a slow rise in occupancy followed by a slow fall while offset stays constantly low
                observed_door_bboxes = self.observed_door_bboxes['door_bboxes']
                observed_door_bboxes.append(metrics)
                #print("PASSOVER metrics: ", metrics)
                if len(observed_door_bboxes) > STEPS_TO_LOOK_AT:
                    # if we have more than 5, then trim from bottom
                    observed_door_bboxes.pop(0)

                if len(observed_door_bboxes) >= STEPS_TO_LOOK_AT:
                    # always look at the last 5
                    offset_uniformly_small = all([m['normalized_offset'] < 0.20 for m in observed_door_bboxes])
                    # now find out if we have a slow rise and drop of high occupancies
                    occupancy_always_high = all([m['occupancy_ratio'] > 0.85 for m in observed_door_bboxes])
                    occupancies = [m['occupancy_ratio'] for m in observed_door_bboxes]
                    peaks, _ = find_peaks(occupancies)
                    only_one_peak = (len(peaks) == 1)

                    walked_only_forward = all([act == 'MoveAhead' for act in self.current_active_action_gen.actions_taken[:STEPS_TO_LOOK_AT]])

                    if only_one_peak and occupancy_always_high and offset_uniformly_small and walked_only_forward:
                        #print("PASSOVER DETECTED")
                        passover_detected = True

                # if len(observed_door_bboxes) < 1:
                #     # If there is no current results, then create a new branch and store current result there
                #     #observed_door_bboxes.append([occ_ratio])
                #     observed_door_bboxes.append([metrics])
                # else:
                #     # if we already have something, then let's go through all branches and see where our new metric belongs
                #     branch_found = False
                #     print("PASSOVER metrics: ", metrics)
                #     for door_branch in observed_door_bboxes:
                #         last_occ = door_branch[-1]['occupancy_ratio']
                #         last_co = door_branch[-1]['normalized_offset']
                #         # only accept a reading if it's within 10% of previous reading and bigger than before
                #         if (occ_ratio > last_occ
                #                 and ((occ_ratio - last_occ) / last_occ) <= 0.05):
                #             #door_branch.append(occ_ratio)
                #             door_branch.append(metrics)
                #             branch_found = True
                #             # now analyze this branch and see if we can detect a passover
                #             if (len(door_branch) >= 3 and occ_ratio > 0.96
                #                 and (abs(center_offset - last_co) / last_co <= 0.05)
                #                 and center_offset <= 0.05):
                #                 passover_detected = True
                #                 print("PASSOVER: ", door_branch)
                #                 #self.reset_observed_door_bboxes()
                #     if not branch_found:
                #         # if no suitable branch was found, then create a new one
                #         #observed_door_bboxes.append([occ_ratio])
                #         observed_door_bboxes.append([metrics])
        return passover_detected

    def add_door_in_current_transition_run(self, track_id, bbox, door_pic, whole_pic = None):
        """
        When we transit to a different room, we want to have a good set of doors that lead us there. This collection
        will allow tracking them.
        :param track_id: YOLO track_id
        :param bbox: bbox from the original image might be useful to infer the size of the door or distance to it
        :param door_pic: cropped door
        :return:
        """
        # self.doors_in_current_transition_run.append({'track_id': track_id, 'bbox': bbox, 'door_pic': door_pic, 'whole_pic': whole_pic})

        # Look at this track id in the history. If the current occupation is similar to last one, then add,
        # if not, then rename previous track_ids to something new and store this with the current track id
        _, cur_relative_distance, _, _ = self.check_door_proximity(bbox)
        if track_id in self.doors_in_current_transition_run.keys():
            # only treat this image as belonging to the same track_id if the difference between this and previous
            # relative distances is less than 10%
            prev_relative_distance = self.doors_in_current_transition_run[track_id][-1]['relative_distance']
            if abs(prev_relative_distance - cur_relative_distance) > 0.1:
                # if distance is too large, then separate this track_id from previous sequence
                current_track_id_indexes = [item for item in self.doors_in_current_transition_run.keys() if str(track_id) in str(item)]
                index_count = len(current_track_id_indexes)
                self.doors_in_current_transition_run[str(track_id) + "_" + str(index_count)] = self.doors_in_current_transition_run.pop(track_id)
                self.doors_in_current_transition_run[track_id] = []
        else:
            self.doors_in_current_transition_run[track_id] = []

        #print('AE: appending: ', track_id, ' : ', {'track_id': track_id, 'bbox': bbox, 'relative_distance': cur_relative_distance}, 'cur: ', self.doors_in_current_transition_run)
        self.doors_in_current_transition_run[track_id].append({'track_id': track_id, 'bbox': bbox, 'relative_distance': cur_relative_distance, 'door_pic': door_pic, 'whole_pic': whole_pic})

    def reset_last_room_type_identifations(self):
        self.room_type_id_last10 = []
        self.room_detections_last10 = []

    def process_incoming_image(self, pil_image):
        '''
        Receive an image on every step during an SNP work - steps that we need to take for all SNPs.
        Basically pass it to YOLO to check what's in it and detect room type and so on.
        :param pil_image:
        :return:
        '''
        # what can we see in the image?
        objs_in_image_res = self.detect_objects_in_image(np.stack([pil_image], axis=0))
        item_infos = objs_in_image_res['item_infos']
        objs_in_image = set([item['name'] for item in item_infos])
        instability_info = objs_in_image_res['instability_info']
        room_transition_spotted = False

        # find out what room it is based on the items
        room_detection = self.item_infos_to_roomtype(item_infos)
        #print("RD: ", room_detection, " self.room_detections_last10: ", self.room_detections_last10)

        # This is how we will store transfers between rooms:
        #  1) Store 10 images in a buffer at all times.
        #  2) At each step do a quick ID of the room if there's enough items. If not enough, use full ID with picture
        #  3) Once a change of room type is reliably detected, analyze the last 10 images. Check if we see doors.
        #  4) Those images with doors (or alternatively the first half images of the transition) get embedded and aggregated.
        #  5) The aggregate is stored as a transition between room type 1 and room type 2.
        # Now we will try to ID the room type
        # collect last 10 images
        room_type = room_detection['room_type']
        #print("RT: ", room_type)
        if room_type != None and room_type != room_type.NOT_KNOWN and room_type != room_type.NOT_CLASSIFIED:
            #print("detected RT: ", room_type, objs_in_image)
            # keep last 10 IDs that were successfully identified
            self.room_detections_last10.append(room_detection)

            # update using instability info if needed
            self.update_room_detections_after_instability(instability_info)

            if len(self.room_detections_last10) > 10:
                #self.room_type_id_last10 = self.room_type_id_last10[1:]
                #self.room_detections_last10 = self.room_detections_last10[1:]
                self.room_detections_last10.pop(0)

            self.room_type_id_last10 = [rd['room_type'] for rd in self.room_detections_last10]

            #print("AE: RT: ", self.room_type_id_last10)

            # Here we evaluate room type clusters
            if len(self.room_type_id_last10) >= 10:
                # Use standard library Counter to find the dominant room type in the buffer
                room_counts = Counter(self.room_type_id_last10)
                most_common_room, count = room_counts.most_common(1)[0]

                # Only transition if the dominant room has changed AND meets a threshold (e.g., 7/10 frames)
                #if most_common_room != self.current_room_type and count >= 6:
                if count >= 6 and self.transition_likely_happened and not self.is_room_nonsense(most_common_room): # this should detect even cases where we went from one BEDROOM to another BEDROOM
                    # Trigger your embedding storage and transition mechanics here
                    self.prev_room_type = self.current_room_type
                    self.current_room_type = most_common_room
                    if self.last_dr_SNP_confirmed_room == RoomType.NOT_KNOWN:
                        self.last_dr_SNP_confirmed_room = self.current_room_type
                    room_transition_spotted = True
                # else:
                #     print("AE: most_common_room: ", most_common_room, " count: ", count)

        # if we have an open door, then remember that
        #self.detect_open_door_in_image(pil_image)
        if "OPENDOOR" in objs_in_image:
            self.open_door_incidence_last10.append(True)

            # Now go through all items detected in the image and crop the doors, so that we store them for later.
            # Take note of the track_id for each door- we'll use that to analyze different tracks and estimate
            # which track_id designates a specific sequence of the doors of interest (sequence of doors for the
            # current transition, for example).
            door_bboxes = []
            for item in item_infos:
                if item['name'] == 'OPENDOOR':
                    track_id = item['track_id']
                    bbox = item['bbox']
                    door_bboxes.append(bbox)
                    door_only_pic = self.crop_bbox_from_pil(pil_image, bbox)

                    if track_id > -1:
                        self.add_door_in_current_transition_run(track_id, bbox, door_only_pic, pil_image)
            self.detect_passing_through_door(door_bboxes)
        else:
            self.open_door_incidence_last10.append(False)
            self.detect_passing_through_door(None)
            #print("AE: Adding door_track_ids: NONE")

        if len(self.open_door_incidence_last10) > 10:
            #self.open_door_incidence_last10 = self.open_door_incidence_last10[1:]
            self.open_door_incidence_last10.pop(0)

        # store FPVs
        self.fpv_images_last_x.append(pil_image)
        if len(self.fpv_images_last_x) > self.IMGS_TO_KEEP:
            #self.fpv_images_last_x = self.fpv_images_last_x[1:]
            self.fpv_images_last_x.pop(0)

        # If room transition spotted, then we want to manage objects seen in the previous room
        # TODO: Handle when one of the rooms is NOT_KNOWN, so that we avoid rogue transitions and delay the
        #  registration of the transition until we know both room types
        if room_transition_spotted:
            self.process_room_transition(skip_storing_data=self.DEBUG)

        # collect seen objects for this room type (or room)
        self.objs_in_current_room = self.objs_in_current_room.union(objs_in_image)

        # if we have a defined current room, then store that room's objects in the dict
        if (not self.is_room_nonsense(self.current_room_type)):
            self.objects_by_room[self.current_room_type] = self.objs_in_current_room

        # Doors are important objects. If we have just spotted one, then we want to know if we have seen this door
        # before and whether we want to paint over it to force DR SNP to ignore it and look for another door or whether
        # we want to explore it.
        doors_info = []
        if 'OPENDOOR' in objs_in_image and not self.DEBUG:
            doors_info = self.recognize_doors_in_single_image(pil_image, item_infos)

        return item_infos, objs_in_image, instability_info, room_detection, room_transition_spotted, doors_info

    def check_door_proximity(self, bbox, frame_width=600, frame_height=600, centering_threshold=0.30, proximity_threshold=0.30):
        """
        Checks if a door is close enough to confidently identify/block,
        using a normalized vertical scale factor to bypass width variations.

        Args:
            bbox: List [xmin, ymin, xmax, ymax]
            frame_height: The absolute height of the raw camera frame (e.g., 600)
            proximity_threshold: The minimum portion of the screen height the door must occupy
        """
        xmin, ymin, xmax, ymax = bbox

        # Calculate vertical height in pixels
        door_pixel_height = ymax - ymin

        # Calculate what percentage of the camera's field of view the door height occupies
        occupancy_ratio = door_pixel_height / frame_height

        # If occupancy ratio is 0.25, the door takes up 25% of the frame vertically
        is_near = occupancy_ratio >= proximity_threshold

        # Centering Calculation
        # Find the horizontal center point of the door's bounding box
        door_center_x = (xmin + xmax) / 2.0
        # Find the ideal center point of the camera sensor
        frame_center_x = frame_width / 2.0

        # Calculate absolute horizontal pixel offset from center
        pixel_offset_x = door_center_x - frame_center_x

        # Normalize the offset relative to total width so it scales across different resolution configurations
        normalized_offset_x = abs(pixel_offset_x) / frame_width
        is_centered = normalized_offset_x <= centering_threshold

        metrics = {
            'occupancy_ratio': round(occupancy_ratio, 4),
            'normalized_offset': round(normalized_offset_x, 4),
            'pixel_offset': pixel_offset_x  # Positive means door is to the right, negative means left
        }

        return is_near, occupancy_ratio, is_centered, metrics

    def is_this_door_known(self, pil_image, bbox, source_snp = "DR"):
        door_only_pic = self.crop_bbox_from_pil(pil_image, bbox)
        # If we've spotted an OPENDOOR, then let's query if this door has been seen from other
        # angles and distances.
        stored_door_info = self.qry_door_pics_of_transition(door_only_pic, source_snp)

        if ((stored_door_info['qry_results'] and
                len(stored_door_info['qry_results']) > 0 and
                stored_door_info['qry_results'][0]['similarity'] > 0.8)
            and (stored_door_info['qry_results'][0]['room_from'] == self.current_room_type.name)):
            return True
        else:
            if stored_door_info['qry_results'] and len(stored_door_info['qry_results']) > 0:
                print("AE: Stored Door Info: ", stored_door_info['qry_results'][0]['similarity'], ' ', stored_door_info['qry_results'][0]['room_from'], ' -> ', stored_door_info['qry_results'][0]['room_to'], ' # cur: ', self.current_room_type.name)
            return False

    def is_room_nonsense(self, room_type):
        if (room_type == None
            or room_type == RoomType.NOT_KNOWN
            or room_type == RoomType.NOT_CLASSIFIED):
            return True
        else:
            return False

    def actions_to_do_when_snp_reset(self):
        """
        If the SNP needs to reset, we may want to do something with the client- like clearing out current door collection
        :return:
        """
        self.reset_doors_in_current_transition_run()
        # TODO: We execute this when door finder SNP has to paint over a known door and reset.
        #  do we want to process door images with: self.prepare_door_pics_and_fpvs_after_door_SNP(...) and store them
        #  in such case? To improve the detection and next time recognize such doors from further away.

    def process_incoming_image_dr(self, pil_image):
        '''
        Receive an image on every step during DR SNP work and process it.
        :param pil_image:
        :return:
        '''
        # let's try to ID the room.
        item_infos, objs_in_image, instability_info, room_detection, room_transition_spotted, doors_info = self.process_incoming_image(pil_image)

        # TODO: How about instead of painting the doors, we just don't execute an action? - TRIED, doesn't move at all.
        bboxes_to_cover = [di['bbox'] for di in doors_info if di['door_known']]

        # If we have only one door in this room, then don't cover any bboxes
        if len(self.doors_in_current_room.keys()) < 2 or self.per_SNP_broke_out_of_loop:
            bboxes_to_cover = None

        # If we have at least five doors in the recent history, then start querying if we know anything about them
        # because we could be near a transit to another room.
        # Here we asemble the last few pictures from history and send them all to embed and compare with records in
        # the vector databse to know if we have seen similar sequence before, indicating whether we've crossed this door
        # or not.
        if False and sum(self.open_door_incidence_last10) > 5 and len(self.fpv_images_last_x) > 5 and not self.DEBUG:#self.IMGS_TO_EMBED:
            imgs_to_embed = self.fpv_images_last_x[-5:]  # get last images -- self.IMGS_TO_EMBED
            qry_result = self.qry_door_transition(np.stack(imgs_to_embed))

            if qry_result and qry_result['success'] and len(qry_result['qry_results']) > 0 and qry_result['qry_results'][0]['similarity'] >= 0.92:
                # we are recognizing a transit through a door that we have done before
                # TODO: figure out what we want to do with that. - This is where we recognize a transit to another room
                #   (could be anything in the FPV- not just doors). The other place (in self.process_incoming_image(...))
                #   is where we spot a door and want to understand if it's a door and analyze it and that gives us
                #   bboxes_to_cover here, which lets us decide if we want to block them before we've come any closer.
                best_match = qry_result['qry_results'][0]
                print(f"I am 100% sure I am walking from {best_match['room_from']} to {best_match['room_to']}, conf = {best_match['similarity']}")
                #self.scene_navigator.interrupt_navigation(self.callback_from_interrupted_snp)

        # If we're doing a DirDoor SNP, then we want to look at all bboxes of doors in this picture and find out
        # if any of them is what we want to go through. If so, then calculate direction and pass that in the observation.
        door_dir = 0.0 # marking as invisible for now
        if self.current_active_SNP == SNPType.DIRECTED_DOOR_FINDER:
            for di in doors_info:
                door_img = self.crop_bbox_from_pil(pil_image, di['bbox'])
                if self.is_this_selected_directed_door(pil_image, door_img):
                    _, _, is_centered, metrics = self.check_door_proximity(di['bbox'])
                    if is_centered:
                        door_dir = 2.0
                    elif metrics['pixel_offset'] < 0.0: # door is on the left
                        door_dir = 1.0
                    elif metrics['pixel_offset'] >= 0.0: # door is on the left
                        door_dir = 3.0

                    # update the selected door with the latest image
                    self.store_directed_door(pil_image, door_img, self.current_room_type)
                    print("Y", sep="", end="")
                else:
                    print("N", sep="", end="")

        if room_transition_spotted:
            #print("TRANS DR: ", self.room_type_id_last10, self.prev_room_type, self.current_room_type)
            print("TRANS DR: ", self.prev_room_type, self.current_room_type)

        # TODO: Do we honour the SNP terminating the episode after it's been at it for too long?

        # The boolean parameter here determines whether we will have the whole picture grayed out (True) or just the door (False)
        return {'vpr_info': (bboxes_to_cover, False), 'extra_obs': {'doordir': door_dir}}

    def recognize_doors_in_single_image(self, pil_image, item_infos):
        doors_info = []
        for item in item_infos:
            if item['name'] == 'OPENDOOR':
                bbox = item['bbox']
                yolo_trc = {'yolo_trc': item['track_id']}
                # If we've spotted an OPENDOOR, then let's query if this door has been seen from other
                # angles and distances. And if we know this door and it is leading where we don't want to go,
                # then we may want to paint over it.
                door_analysis = self.analyze_door(pil_image, bbox)
                door_analysis.update(yolo_trc) # adding YOLO track ID to the analysis results
                doors_info.append(door_analysis)
                # door_analysis['door_info'] contains ID, room_from, room_to and similarity
                # door_analysis itself also contains door_known and bbox

        #return known_door_bboxes, unknown_door_bboxes
        return doors_info

    def collect_door_in_this_room(self, new_door_info):
        # Add the detected door to the doors of the current room. If such door already exists, then we know
        # about this door already, if not, then we should explore it.

        # new_door_info['door_info'] contains ID, room_from, room_to and similarity
        # new_door_info itself also contains door_known and bbox
        door_actual_info = new_door_info['door_info']
        bbox = new_door_info['bbox']
        door_known = new_door_info['door_known']
        room_from = door_actual_info['room_from']
        room_to = door_actual_info['room_to']
        sim = door_actual_info['similarity']
        id = door_actual_info['id']

        self.doors_in_current_room[id] = {'room_from': room_from, 'room_to': room_to}

    def analyze_door(self, pil_image, bbox):
        door_only_pic = self.crop_bbox_from_pil(pil_image, bbox)
        # If we've spotted an OPENDOOR, then let's query if this door has been seen from other
        # angles and distances.
        stored_door_info = self.qry_door_pics_of_transition(door_only_pic, source_snp=self.current_active_SNP.short_code())
        door_info = dict()
        door_known = False

        if ((stored_door_info['qry_results'] and
             len(stored_door_info['qry_results']) > 0 and
             stored_door_info['qry_results'][0]['similarity'] > 0.8)
                and (stored_door_info['qry_results'][0]['room_from'] == self.current_room_type.name)):
            door_info = {'id': stored_door_info['qry_results'][0]['id'],
                               'room_from': stored_door_info['qry_results'][0]['room_from'],
                               'room_to': stored_door_info['qry_results'][0]['room_to'],
                               'similarity': stored_door_info['qry_results'][0]['similarity']}
            door_known = True
        else:
            door_info = {'id': -1,
                         'room_from': self.current_room_type.name,
                         'room_to': 'NOT_KNOWN',
                         'similarity': -1.0}
            door_known = False

        return {'door_known': door_known, 'door_info': door_info, 'bbox': bbox}

    def callback_from_interrupted_snp(self):
        print("AE: SNP INTERRUPTED AND SCENE NAVIGATOR CALLED BACK. Current active: ", self.current_active_SNP)
        # if we interrupted a door walker, then we probably want to go back to the room centre, but we can't launch
        # that SNP directly from here because this interrupt function needs to exit so that self.scene_navigator.navigate_to_goal()
        # can complete and set self.current_active_SNP to NONE and only then we should launch the new SNP.
        if self.current_active_SNP == SNPType.DOOR_FINDER:
            # Instead of calling it, push the function reference to our queue
            print("AE: Enqueuing remedy actions...")
            # TODO: consider door finding task to be a sequence of perimeter SNP until we see a door + door finder
            #  instead of just door finder SNP alone. That should allow for discovery of other doors after we've reset
            #  the RSSM state with the is_first flag.
            #self.remedy_commands.append(self.go_to_room_centre)
            #self.remedy_commands.append(self.do_random_rotation)
            self.remedy_commands.append(self.go_to_perimeter_of_room)
            self.remedy_commands.append(self.go_to_next_room)
            self.dr_action_gen.reset()
        elif self.current_active_SNP == SNPType.ROOM_CENTRE_FINDER:
            self.rc_action_gen.reset()
        elif self.current_active_SNP == SNPType.PERIMETER_WALKER:
            self.per_action_gen.reset()
        elif self.current_active_SNP == SNPType.DIRECTED_DOOR_FINDER:
            self.ddr_action_gen.reset()
        elif self.current_active_SNP == SNPType.STRAIGHT_WALKER:
            self.sw_action_gen.reset()

    def process_incoming_image_rc(self, pil_image):
        '''
        Receive an image on every step during RC SNP work and process it.
        :param pil_image:
        :return:
        '''
        # let's try to ID the room.
        item_infos, objs_in_image, instability_info, room_detection, room_transition_spotted, doors_info = self.process_incoming_image(pil_image)

        if self.current_active_SNP == SNPType.STRAIGHT_WALKER:
            # implement here interruption when door is near enough that DDR should definitely go through once switched on
            pass

        if room_transition_spotted:
            #print("TRANS RC: ", self.room_type_id_last10, self.prev_room_type, self.current_room_type)
            print("TRANS ", self.current_active_SNP.short_code(), ": ", self.prev_room_type, self.current_room_type)

        # Not sure what else we might want to do in the room centre finder - at least for now while I'm focussing on environment exploration.

    def process_incoming_image_per(self, pil_image):
        '''
        Receive an image on every step during PER SNP work and process it.
        :param pil_image:
        :return:
        '''
        # let's try to ID the room.
        item_infos, objs_in_image, instability_info, room_detection, room_transition_spotted, doors_info = self.process_incoming_image(pil_image)

        # TODO: Implement loop detection - if we've seen some scene before and it keeps repeating very similarly, then
        #  we've done a perimeter and need to stop it and do DOOR SNP, even if PER SNP hasn't explicitly stopped yet.

        if room_transition_spotted:
            #print("TRANS PER: ", self.room_type_id_last10, self.prev_room_type, self.current_room_type)
            if (self.prev_room_type != self.current_room_type):
                print("TRANS PER: ", self.prev_room_type, self.current_room_type)

        # If we want some special command to be executed before real command (e.g. to turn away from the doors), then
        # we will set this to a dictionary containing special_cmd key
        ret_val = None

        # Not sure what else we might want to do in the perimeter finder - at least for now while I'm focussing on environment exploration.

        # # Run perimeter finder for 100 steps only to promote room exploration before we resort to RC SNP
        # if self.per_action_gen.steps_after_reset >= 50:
        #     self.scene_navigator.interrupt_navigation(self.callback_from_interrupted_snp)


        # # if there is an unknown door, then let's explore it. We should attempt to walk through it, but will door SNP
        # # alone do it? At least we should center it into our FPV and perhaps then switch on DR SNP. Let's do that
        # # when the door is sufficiently close and more or less centered within the screen, then we want to interrupt
        # # this perimeter finder SNP and let the system continue with door finder SNP.
        # if len(unknown_door_bboxes) > 0:
        #     for bbox in unknown_door_bboxes:
        #         door_is_near, occupancy, door_is_centered, metrics = self.check_door_proximity(bbox)
        #         # if not self.is_this_door_known(pil_image, bbox, source_snp="PER"):
        #         #     print("AE: PER interrupting: unknown bbox: ", bbox)
        #         #     self.scene_navigator.interrupt_navigation(self.callback_from_interrupted_snp)
        #         #     break
        #         # TODO: Count how many similar (at some threshold, maybe ~80%) detections of a door we have. If we have only a few,
        #         #  then treat it as unexplored door, otherwise as an explored one. Also, develop logic for when we decide that
        #         #  a room has been explored (no more new doors). Perhaps using a tree structure to store embeddings?
        #         if (door_is_near
        #                 and not(self.is_room_nonsense(self.current_room_type)) # if we don't know what room we're in, then we must either relax classification criterion in self.is_this_door_known(...) or not classify here for known door
        #                 and door_is_centered
        #                 and not(self.is_this_door_known(pil_image, bbox, source_snp="PER"))):
        #             print("AE: PER interrupting: ", metrics)
        #             # TODO: Consider if we want to store door images or general look of the place.
        #             door_pic = self.crop_bbox_from_pil(pil_image, bbox)
        #             self.store_door_images_of_transition([(door_pic, bbox)], self.current_room_type,
        #                                                  RoomType.NOT_CLASSIFIED, source_snp="PER")
        #             self.scene_navigator.interrupt_navigation(self.callback_from_interrupted_snp)
        #             break
        #         else:
        #             # TODO: Should we center the agent to face the door if the only problem was centering
        #             #  and launch DR SNP anyway?
        #             #print("AE: per not reset, unknown door not qualified: ", metrics, " self.current_room_type: ", self.current_room_type)
        #             pass

        # Here in PER SNP we want to collect info about the doors that we see. Later in DR SNP we might need to use
        # this data to decide if we want to paint over a specific door or not. For example if we only have
        # one door in a room, then we may not want to stop the agent going through it even if it already
        # has explored it.
        for di in doors_info: self.collect_door_in_this_room(di)

        # TODO: If we see a door nearby, can we turn away from it?
        #print("len(all_door_bboxes) = ", len(all_door_bboxes))
        if len(doors_info) > 0:
            for di in doors_info:
                # apart from bbox, we also have here a door_known Flag
                # and door_info collection containing ID stored in vector database if present or -1 if not.
                # door_info collection also contains room_from, room_to and similarity
                bbox = di['bbox']
                door_is_near, occupancy, door_is_centered, metrics = self.check_door_proximity(bbox)
                print("door params = ", door_is_near, occupancy, door_is_centered, metrics)
                if (door_is_near
                        and not (self.is_room_nonsense(
                            self.current_room_type))  # if we don't know what room we're in, then we must either relax classification criterion in self.is_this_door_known(...) or not classify here for known door
                ):#and door_is_centered):
                    #print("H1")
                    is_door_anchored, anchor_id = self.are_last_x_steps_anchored()
                    if is_door_anchored:
                        #print("H1.1")
                        # if the door is good, but the view IS anchored, then we have detected a loop and want to break it -
                        # either now or after another occurence in which case we'll need the record ID from Vector DB.
                        self.register_anchor_id(anchor_id)
                        #print("ANCHOR ID: ", anchor_id, " len: ", self.anchor_ids[anchor_id])
                        if self.anchor_ids[anchor_id] > 1:
                            #print("H1.1.1")
                            #print("AE: PER a loop was detected: ", metrics)
                            # self.scene_navigator.interrupt_navigation(self.callback_from_interrupted_snp)
                            # break
                            # TODO: we want to go out through the same door that we went in. For that we'll need to keep track
                            #  what room it was (during DOOR SNP) and query here the door pic to know if we're looking at the
                            #  right door. We can do that by querying already collected DR SNP transitions and comparing what
                            #  room they're leading to with what room we came from.
                            #
                            #  self.last_dr_SNP_confirmed_room contains strictly the last room type that we had while doing
                            #  DOOR SNP and it is not necessarily self.prev_room_type because self.prev_room_type might
                            #  still not be set at this point where we are already running PER SNP (room transition may not
                            #  yet have been processed).
                            qry_result = self.qry_door_transition(np.stack([pil_image]))

                            if qry_result and qry_result['success'] and len(qry_result['qry_results']) > 0:
                                best_match = qry_result['qry_results'][0]
                                #print("H1.1.1.1")
                                if best_match['similarity'] >= 0.80:
                                    #print("H1.1.1.1.1")
                                    # The image we're looking at is a gateway to some room. If it is the same as
                                    # self.last_dr_SNP_confirmed_room then we can assume that we're returning to the room we came from.
                                    if best_match['room_to'] == self.last_dr_SNP_confirmed_room.name:
                                        #print("H1.1.1.1.1.1")
                                        print("AE: PER interrupting to go back to where we came from")
                                        # Store this door for DDR SNP
                                        door_img = self.crop_bbox_from_pil(pil_image, bbox)
                                        # store this door embedding for DDR SNP to direct to
                                        self.store_directed_door(pil_image, door_img, self.current_room_type)
                                        self.scene_navigator.interrupt_navigation(self.callback_from_interrupted_snp)
                                        break
                                    else:
                                        #print("H1.1.1.1.1.2")
                                        ret_val, break_or_not = self.handle_anchor_count_and_special_cmd(anchor_id, metrics,
                                                                                                         pil_image, bbox,
                                                                                                         msg="AE: Didn't qualify for the door leading back: conf = " + str(best_match['similarity']) + " room in DB: " + str(best_match['room_to']) + " cur room: " + str(self.last_dr_SNP_confirmed_room.name))
                                        if break_or_not: break
                                else:
                                    #print("H1.1.1.1.2")
                                    ret_val, break_or_not = self.handle_anchor_count_and_special_cmd(anchor_id, metrics,
                                                                                                     pil_image, bbox,
                                                                                                     msg="AE: Didn't match known door: conf = " + str(best_match['similarity']) + " room in DB: " + str(best_match['room_to']) + " cur room: " + str(self.last_dr_SNP_confirmed_room.name))
                                    if break_or_not: break
                            else:
                                #print("H1.1.1.2")
                                # Such Image hasn't been embedded at all, but we do have a loop detected on an anchor. We probably
                                # never switched on DR SNP for this room yet.
                                ret_val, break_or_not = self.handle_anchor_count_and_special_cmd(anchor_id, metrics,
                                                                                                 pil_image, bbox,
                                                                                                 msg = "Door unknwon... Interrupting because self.anchor_ids[anchor_id] = " + str(self.anchor_ids[anchor_id]) + " (exploring new room)")
                                if break_or_not: break
                        else:
                            #print("H1.1.2")
                            # door visible, but not acted upon because anchor seen less than 2 times. Might only turn away from the door.
                            ret_val, break_or_not = self.handle_anchor_count_and_special_cmd("-1", metrics,
                                                                                             pil_image, bbox,
                                                                                             msg="First anchor door... checking if need to turn away")
                    else:
                        #print("H1.2")
                        # if we have a good door in view and the last few steps are not anchored, then remember this anchor
                        self.store_last_x_steps_anchor_view(self.current_room_type)
                        break
                else:
                    #print("H2")
                    # either the door is not near or current room is nonsense. Let's see if we need to turn away from
                    # that door, so pass anchor_id = -1 to avoid doing anything else
                    ret_val, break_or_not = self.handle_anchor_count_and_special_cmd("-1", metrics, pil_image, bbox, msg="Some odd door... checking if need to turn away")
                    # Here we should probably clear the self.prev_anchor_id so that we can start looking at it again
                    #print("DOOR PROX NOQUAL: ", door_is_near, occupancy, door_is_centered, metrics, self.current_room_type)
                    self.prev_anchor_id = -1
        else:
            # no door seen
            # Here we should probably clear the self.prev_anchor_id so that we can start looking at it again
            self.prev_anchor_id = -1

        return ret_val

    def handle_anchor_count_and_special_cmd(self, anchor_id, metrics, pil_image, bbox, msg = ""):
        ret_val = None
        break_or_not = False
        if len(msg) > 0: print(msg)
        if anchor_id != "-1" and self.anchor_ids[anchor_id] > 2:
            self.per_SNP_broke_out_of_loop = True
            print("Door unknwon... Interrupting because self.anchor_ids[anchor_id] = ",
                  self.anchor_ids[anchor_id])

            # store this door embedding for DDR SNP to direct to
            door_img = self.crop_bbox_from_pil(pil_image, bbox)
            self.store_directed_door(pil_image, door_img, self.current_room_type)
            self.scene_navigator.interrupt_navigation(self.callback_from_interrupted_snp)

            break_or_not = True
        else:
            # we have only seen this door less than 3 times, but if we're in PER SNP, then we
            # want to prevent accidental walks through a door, so let's turn away from it.
            # To decide which direction we turn, we need to look at the metrics, which is
            # a dictionary like this: {'occupancy_ratio': 0.7003, 'normalized_offset': 0.4152, 'pixel_offset': 249.12026977539062}
            if metrics['occupancy_ratio'] > 0.90 and metrics['normalized_offset'] < 0.25:
                # if metrics['pixel_offset'] >= 0.0:  # door is to the right
                #     ret_val = {'special_cmd': "TURN90R"}
                # elif metrics['pixel_offset'] < 0.0:  # door is to the left
                #     ret_val = {'special_cmd': "TURN90L"}
                print("SPECIAL CMD ISSUED: ", ret_val)
                break_or_not = False

        return ret_val, break_or_not

    def store_last_x_steps_anchor_view(self, current_room):
        """
        Collect last x images (perhaps 5 or 10 might be sufficient) and send them to server to embed and average and
        store as an anchor point

        Args:

        :param path_imgs:
        :return:
        """

        if len(self.fpv_images_last_x) > 5 and not self.DEBUG:#self.IMGS_TO_EMBED:
            anchor_imgs = self.fpv_images_last_x[-5:]  # get last images -- self.IMGS_TO_EMBED
            anchor_imgs = np.stack(anchor_imgs)
        else:
            return None

        # Serialize the images
        data = {
            'shape': anchor_imgs.shape,
            'dtype': str(anchor_imgs.dtype),
            'bytes': anchor_imgs.tobytes(),
            'action': "store_anchor_point",
            'current_room': current_room.name,
            'module': "path_comparator"
        }

        ## debug
        self.anchor_points_stored += 1
        path_id = "ANCHOR_" + str(self.door_transitions_stored)
        os.makedirs(path_id, exist_ok=True)
        cnt = 0
        #print("STORING ", len(path_imgs), " images. early_or_late = ", early_or_late)
        for img in anchor_imgs:
            cnt += 1
            cv2.imwrite(os.path.join(path_id, str(cnt) + ".png"), img)
        ## /debug

        # Send request
        self.llm_socket.send_pyobj(data)

        # Wait for response (this BLOCKS until Jetson replies)
        try:
            response = self.llm_socket.recv_pyobj()
            return response
        except zmq.ZMQError as e:
            print(f"Error receiving response: {e}")
            return None

    def are_last_x_steps_anchored(self):
        """
        Collect last x number of FPV images and check whether they comprise a previously stored anchor
        :return:
        """

        if len(self.fpv_images_last_x) > 5 and not self.DEBUG:#self.IMGS_TO_EMBED:
            anchor_imgs = self.fpv_images_last_x[-5:]  # get last images -- self.IMGS_TO_EMBED
            anchor_imgs = np.stack(anchor_imgs)
        else:
            return False, -1

        # Serialize the images
        data = {
            'shape': anchor_imgs.shape,
            'dtype': str(anchor_imgs.dtype),
            'bytes': anchor_imgs.tobytes(),
            'action': "qry_anchor_point",
            'module': "path_comparator"
        }

        # Send request
        self.llm_socket.send_pyobj(data)

        # Wait for response (this BLOCKS until Jetson replies)
        try:
            response = self.llm_socket.recv_pyobj()
        except zmq.ZMQError as e:
            print(f"Error receiving response: {e}")
            response = None

        if (response and (response['qry_results'] and
                len(response['qry_results']) > 0 and
                response['qry_results'][0]['similarity'] > 0.8)):
            #and (stored_door_info['qry_results'][0]['room_from'] == self.current_room_type.name)):
            return True, response['qry_results'][0]['id']
        else:
            if response and response['qry_results'] and len(response['qry_results']) > 0:
                print("AE: Anchor Point Info: ", response['qry_results'][0]['similarity'], ' anchor_id: ', response['qry_results'][0]['id'], ' rt: ', response['qry_results'][0]['current_room'], ' # cur: ', self.current_room_type.name)
            return False, -1

    def update_room_detections_after_instability(self, instability_info):
        if instability_info is None or len(instability_info) <= 0: return

        affected_ids = [instability['track_id'] for instability in instability_info]
        updated_rds = []

        # go through our collected room detections and check if we need to re-detect
        for rd in self.room_detections_last10:
            updated_rd_items = []
            item_infos_updated = False
            # look at each item
            for ii in rd['item_infos']:
                # if the track_id is affected, then exclude this item
                if ii['track_id'] not in affected_ids:
                    updated_rd_items.append(ii)
                else:
                    #print("AE: throwing out: ", ii)
                    item_infos_updated = True

            # now we have updated items (either same as before or fewer)
            rd['item_infos'] = updated_rd_items

            # if there was a change, then let's re-classify
            if item_infos_updated:
                new_rd = self.item_infos_to_roomtype(rd['item_infos'])
                #print("AE: reclass:  was: ", rd, " now: ", new_rd)
                # if classification was possible, then store it
                if new_rd['room_type'] != None:
                    updated_rds.append(new_rd)
            else:
                # if no change, then keep original
                updated_rds.append(rd)

        # update what we have
        #print("AE: changed self.room_detections_last10 from: ", self.room_detections_last10, " to: ", updated_rds, " affected_ids: ", affected_ids)
        self.room_detections_last10 = updated_rds
        return updated_rds

    ##
    # Turn a collection of items and their attributes into a room type
    ##
    def item_infos_to_roomtype(self, item_infos):
        objs_in_image = set([item['name'] for item in item_infos])
        objs_in_image_no_commons = objs_in_image - self.common_objs
        # decide how we're going to ID it
        if len(objs_in_image_no_commons) > 0:
            room_type = self.quick_classify_room_by_this_object_set(objs_in_image)
        else:
            #room_type = self.classify_room_by_this_object_set_and_pic(objs_in_image, np.stack([pil_image], axis = 0))
            room_type = None

        return {'room_type': room_type, 'item_infos': item_infos}

    def extract_door_infos_from_current_run(self, debug=False):
        doors_in_current_transition_run_flat = []
        for item in self.doors_in_current_transition_run.items():
            main_track_id = item[0]
            all_track_items = item[1]
            flattened_items = []
            for item in all_track_items:
                item['track_id'] = main_track_id
                flattened_items.append(item)
            doors_in_current_transition_run_flat.extend(flattened_items)

        doors_infos = [
            (item['track_id'],
             float(np.round(self.check_door_proximity(item['bbox'])[1], 2)),
             item['door_pic'],
             item['whole_pic'],
             item['bbox']
             ) for item in doors_in_current_transition_run_flat]

        if debug:
            #print("AE: self.doors_in_current_transition_run : ", [(info_item[0], info_item[1]) for info_item in doors_infos])

            path_id = "debug_door_pics"
            os.makedirs(path_id, exist_ok=True)
            for item in doors_in_current_transition_run_flat:
                img_np = np.array(item['door_pic'])
                img_np_whole = np.array(item['whole_pic'])
                prox = float(np.round(self.check_door_proximity(item['bbox'])[1], 2))
                prox = str(prox).replace('.', '_')
                cv2.imwrite(os.path.join(path_id, f"{item['track_id']}_{prox}.png"), img_np)
                cv2.imwrite(os.path.join(path_id, f"{item['track_id']}_{prox}_w.png"), img_np_whole)

        return doors_infos

    def prepare_door_pics_and_fpvs_after_door_SNP(self):
        """
        So the door finder SNP has completed its job. At some point in the future the SVC will notice that we have
        changed a room and we will trigger room transition function (self.process_room_transition(...)). For it to work,
        we need to prepare the self.door_pics, self.whole_transition_pics and self.bboxes collections and do it in
        such a way that they contain the correct sequence of us transiting the door. This will be analyzed in
        self.analyze_door_trajectories(...) function called from here.
        :return:
        """
        doors_infos = self.extract_door_infos_from_current_run(debug=True)

        # group the self.doors_in_current_transition_run items by track_id
        analysis_report, target_tracks, self.door_pics, self.whole_transition_pics, self.bboxes, self.transition_likely_happened = self.analyze_door_trajectories(doors_infos)
        # If we think we walked into a new room, then reset room classifications so that we start detecting the new
        # room type from clean state
        if self.transition_likely_happened:
            self.last_dr_SNP_confirmed_room = self.current_room_type
            self.reset_last_room_type_identifations()

        self.store_tracked_pics_for_debug(target_tracks)

    ## TODO: Use PER SN as the main one. If it sees door that has already been explored, then continue. If it sees a
    #   door that hasn't been explored, use DR SNP.

    def store_door_pics_and_fpvs_after_perimeter_SNP(self):
        """
        So the perimeter walker SNP has finished and we probably stopped because we saw a door that needs investigation.
        The problem is that we saw the door from some specific angle, where this SNP brough us. Now that we will start
        door finder SNP, it may well take us elsewhere in the room and go through this door from a different angle.
        In the end the currently stored and tracked images will not be used to register the transition and next time
        perimeter finder brings us here, we will trigger again thinking that it's a new door. Therefore we need to
        prepare door images for PER SNP so that we can send them to the vector DB and not trigger on them again.
        :return:
        """
        doors_infos = self.extract_door_infos_from_current_run(debug=True)

        # group the self.doors_in_current_transition_run items by track_id
        # don't set self.transition_likely_happened because we don't really want to process a transition yet- that will
        # be done by door SNP.
        analysis_report, target_tracks, self.door_pics, self.whole_transition_pics, self.bboxes, _ = self.analyze_door_trajectories(doors_infos)
        #self.store_tracked_pics_for_debug(target_tracks)

        if len(self.whole_transition_pics) > 0:
            # TODO: decide if we want to store door pics only or whole FPV.
            # this might be a case of walking through an open plan living room into a kitchen (in which case we won't
            # have a door, or this might be a transition through a door. Regardless of doors, if we have changed a room
            # type, then we store the transition
            # self.store_door_transition(np.stack(self.whole_transition_pics), self.prev_room_type, self.current_room_type,
            #                            False)

            # Now that we've stored transition to a new room, let's also store the looks of the door that brought us
            # here. Store door pics to vector DB pertaining to this transition.
            if len(self.door_pics) > 0:
                self.store_door_images_of_transition(list(zip(self.door_pics, self.bboxes)), self.current_room_type,
                                                     RoomType.NOT_CLASSIFIED, source_snp="PER")
            else:
                print("AE: PER door storage triggered, but no door pictures available: ",
                      [item['track_id'] for item in self.doors_in_current_transition_run.values()])

            self.reset_seen_objs()
            self.reset_doors_in_current_transition_run()
            self.reset_door_transition_pics() # next will be walking through a door, so we want it to detect a new transition
            self.reset_anchor_ids()

    def store_tracked_pics_for_debug(self, target_tracks):
        path_id = "debug_chosen_door_pics"
        cnt = 0
        os.makedirs(path_id, exist_ok=True)
        for door_pic in self.door_pics:
            cnt += 1
            img_np = np.array(door_pic)
            cv2.imwrite(os.path.join(path_id, f"{target_tracks[-1][0]}_{cnt}.png"), img_np)

        cnt = 0
        os.makedirs(path_id, exist_ok=True)
        for door_pic in self.whole_transition_pics:
            cnt += 1
            img_np = np.array(door_pic)
            cv2.imwrite(os.path.join(path_id, f"{target_tracks[-1][0]}_w_{cnt}.png"), img_np)

    def analyze_door_trajectories(self, doors_info):
        """
        Analyses door tracking sequences to separate true approaches from brief glances.

        Args:
            raw_tuples: List of (track_id, occupancy_ratio, ...) tuples
        Returns:
            analysis_report: Dict mapping track_id to its telemetry metrics
            target_tracks: List of track_ids that qualify as a definitive approach/breach
        """
        # 1. Group the raw sequence into list of ratios per track_id
        grouped_data = defaultdict(list)
        for track_id, ratio, door_pic, whole_pic, bbox in doors_info:
            detection_info = (ratio, door_pic, whole_pic, bbox)
            grouped_data[track_id].append(detection_info)

        analysis_report = {}
        target_tracks = []
        bboxes = []

        # 2. Extract spatial-temporal statistics per unique door track
        for track_id, detection_infos in grouped_data.items():
            frame_count = len(detection_infos)
            ratios = [item[0] for item in detection_infos]
            door_pics = [item[1] for item in detection_infos]
            whole_pics = [item[2] for item in detection_infos]
            bboxes = [item[3] for item in detection_infos]
            max_ratio = max(ratios)
            min_ratio = min(ratios)

            # Trend indicates if it's generally growing (robot approaching)
            # calculated via simple delta between last and first appearance
            ratio_trend = ratios[-1] - ratios[0]

            analysis_report[track_id] = {
                'frame_count': frame_count,
                'max_occupancy': round(max_ratio, 4),
                'min_occupancy': round(min_ratio, 4),
                'trend': round(ratio_trend, 4),
                'raw_sequence': ratios,
                'door_pics': door_pics,
                'whole_pics': whole_pics,
                'bboxes': bboxes
            }

            # # 3. Dynamic Threshold Constraints (Robotics Filtering Heuristic)
            # # - Frame count > 5: Eliminates tracking flicker or accidental quick sweeps
            # # - Max occupancy >= 0.85: Confirms the robot got physically close to it
            # if frame_count > 5 and max_ratio >= 0.85:
            #     target_tracks.append((track_id, frame_count))

            # This is how we select target_tracks:
            # 1) take last 10 candidates (older than that likely belongs to
            #    transitions to other rooms that were not stored because the room type didn't change (e.g. Bedroom -> Bedroom)
            # 2) From those last 10, order by frame count
            # 3) enforce peak occupancy
            # 4) take one with most frames
            target_tracks.append((track_id, frame_count, max_ratio))

        # for tid in sorted(analysis_report.keys(), key=lambda x: str(x)):
        #     stats = analysis_report[tid]
        #     print(
        #         f"Track ID {tid} | Frames: {stats['frame_count']:2d} | Peak Occupancy: {stats['max_occupancy']:.2f} | Trend: {stats['trend']:+.2f}")

        target_tracks = target_tracks[-10:] # take last 10
        target_tracks = [item for item in target_tracks if item[2] > 0.85]  # enforce peak occupancy
        target_tracks = sorted(target_tracks, key=lambda x: x[1]) # sort by frame count

        transition_likely_happened = False
        if (len(target_tracks) < 1):
            print("BAD TRACKS")
            #exit()
            return analysis_report, target_tracks, [], [], bboxes, transition_likely_happened

        transition_likely_happened = True # if we're here, then we have at least one target track that qualifies with
        # peak occupancy, so we can assume that transition actually happened

        chosen_track_id = target_tracks[-1][0]
        #print("chosen_track_id: ", chosen_track_id)
        chosen_door_pics = analysis_report[chosen_track_id]['door_pics']
        chosen_whole_pics = analysis_report[chosen_track_id]['whole_pics']
        bboxes = analysis_report[chosen_track_id]['bboxes']

        return analysis_report, target_tracks, chosen_door_pics, chosen_whole_pics, bboxes, transition_likely_happened

    def process_room_transition(self, skip_storing_data = False):
        """
        When room has changed (e.g. Door SNP has completed work or we have classified  a new room type),
        this function will do what needs doing- storing doors' images in various ways, etc.

        :param skip_storing_data: For debug purposes: skip storing images in Vector DB

        :return:
        """
        if skip_storing_data:
            if not(self.is_room_nonsense(self.prev_room_type)) and not(self.is_room_nonsense(self.current_room_type)):
                self.reset_seen_objs()
                self.reset_doors_in_current_transition_run()
                self.reset_door_transition_pics()
                self.reset_last_room_type_identifations()
        else:
            # We want to manage objects seen in the previous room
            # If previous room is defined, then reset objects seen in that room because we will store new objects
            # If it is not defined, then assume that we're discovering the room type for the first time and the
            # collected objects need not be erased, but collected for the new room type, which will happen outside this
            # if block.
            if not(self.is_room_nonsense(self.prev_room_type)) and not(self.is_room_nonsense(self.current_room_type)) and len(self.whole_transition_pics) > 0:
                # this might be a case of walking through an open plan living room into a kitchen (in which case we won't
                # have a door, or this might be a transition through a door. Regardless of doors, if we have changed a room
                # type, then we store the transition
                self.store_door_transition(np.stack(self.whole_transition_pics), self.prev_room_type, self.current_room_type, False)

                # Now that we've stored transition to a new room, let's also store the looks of the door that brought us
                # here. Store door pics to vector DB pertaining to this transition.
                if len(self.door_pics) > 0:
                    self.store_door_images_of_transition(list(zip(self.door_pics, self.bboxes)), self.prev_room_type, self.current_room_type)
                else:
                    print("AE: Room transition triggered, but not door pictures available: ", [item['track_id'] for item in self.doors_in_current_transition_run.values()])

                # if we're processing a room transition, then we're bound to have something in the DirDoor SNP records. Let's complete them
                self.complete_directed_door(self.current_room_type)

                self.reset_seen_objs()
                self.reset_doors_in_current_transition_run()
                self.reset_door_transition_pics()
                self.reset_last_room_type_identifations()

    def go_to_room_centre(self):
        """
        Use remote DreamerV3 model on Jetson to put the agent at the centre of the current room
        :return:
        """
        self.rc_action_gen.set_image_receiver(self.process_incoming_image_rc)
        self.current_active_action_gen = self.rc_action_gen
        self.scene_navigator.set_action_gen(self.current_active_action_gen)
        self.current_active_SNP = SNPType.ROOM_CENTRE_FINDER
        print("AE: ROOM_CENTRE_FINDER started")
        self.scene_navigator.navigate_to_goal()
        self.current_active_SNP = SNPType.NONE
        print("AE: ROOM_CENTRE_FINDER ended")
        # TODO: Shall we disable left and right turns for the first few steps when running an RC SNP? That's to
        #  avoid going back to the previous room after we have just walked through the door.

    def go_to_next_room(self):
        """
        Use remote DreamerV3 model on Jetson to go through the nearest door and into the next room
        :return:
        """
        self.dr_action_gen.set_image_receiver(self.process_incoming_image_dr)
        self.dr_action_gen.set_client_procedure_for_snp_reset(self.actions_to_do_when_snp_reset)
        self.current_active_action_gen = self.dr_action_gen
        self.scene_navigator.set_action_gen(self.current_active_action_gen)
        self.current_active_SNP = SNPType.DOOR_FINDER
        print("AE: DOOR_FINDER started")
        self.scene_navigator.navigate_to_goal()
        self.current_active_SNP = SNPType.NONE
        # trigger here a transition to a new room - store door images that we may have just seen
        self.prepare_door_pics_and_fpvs_after_door_SNP()
        print("AE: DOOR_FINDER ended")

    def go_to_perimeter_of_room(self):
        """
        Use remote DreamerV3 model on Jetson to go through the nearest door and into the next room
        :return:
        """
        self.prepare_for_PER_SNP()
        self.per_action_gen.set_image_receiver(self.process_incoming_image_per)
        self.current_active_action_gen = self.per_action_gen
        self.scene_navigator.set_action_gen(self.current_active_action_gen)
        self.current_active_SNP = SNPType.PERIMETER_WALKER
        print("AE: PERIMETER_WALKER started")
        self.scene_navigator.navigate_to_goal()
        self.current_active_SNP = SNPType.NONE
        self.store_door_pics_and_fpvs_after_perimeter_SNP()
        print("AE: PERIMETER_WALKER ended")

    def go_to_next_room_directed(self):
        """
        Use remote DreamerV3 model on Jetson to go through the door directed to and into the next room
        :return:
        """
        # NOTE: we don't have a separate image processing function for DirectedDoor. Instead we share the one with
        # regular door navigator, reusing self.process_incoming_image_dr.
        self.ddr_action_gen.set_image_receiver(self.process_incoming_image_dr)
        self.ddr_action_gen.set_client_procedure_for_snp_reset(self.actions_to_do_when_snp_reset)
        self.current_active_action_gen = self.ddr_action_gen
        self.scene_navigator.set_action_gen(self.current_active_action_gen)
        self.current_active_SNP = SNPType.DIRECTED_DOOR_FINDER
        print("AE: DIRECTED_DOOR_FINDER started")
        self.scene_navigator.navigate_to_goal()
        self.current_active_SNP = SNPType.NONE
        # trigger here a transition to a new room - store door images that we may have just seen
        self.prepare_door_pics_and_fpvs_after_door_SNP()
        #self.clear_all_directed_doors_in_db()

        if not self.transition_likely_happened:
            # delete incomplete DDR records since we can't complete them. This can happen if DirDoor SNP failed to transit through a door
            self.clear_incomplete_directed_doors()

        print("AE: DIRECTED_DOOR_FINDER ended")
        #exit()

    def go_straight_to_boundary(self):
        """
        Use remote DreamerV3 model on Jetson to go straight to the point that we're looking at on the boundary of the room
        :return:
        """
        # NOTE: we don't have a separate image processing function for StraightWalker. Instead we share the one with
        # room center walker, reusing self.process_incoming_image_rc.
        self.sw_action_gen.set_image_receiver(self.process_incoming_image_rc)
        self.sw_action_gen.set_client_procedure_for_snp_reset(self.actions_to_do_when_snp_reset)
        self.current_active_action_gen = self.sw_action_gen
        self.scene_navigator.set_action_gen(self.current_active_action_gen)
        self.current_active_SNP = SNPType.STRAIGHT_WALKER
        print("AE: STRAIGHT_WALKER started")
        self.scene_navigator.navigate_to_goal()
        self.current_active_SNP = SNPType.NONE
        # trigger here a transition to a new room - store door images that we may have just seen
        self.prepare_door_pics_and_fpvs_after_door_SNP()
        #self.clear_all_directed_doors_in_db()
        print("AE: DIRECTED_DOOR_FINDER ended")

    def do_random_rotation(self):
        """
        Just rotate in place (yaw) either left or right anything between 45 and 180 degrees.
        :return:
        """
        self.current_active_action_gen = self.rr_action_gen
        self.scene_navigator.set_action_gen(self.current_active_action_gen)
        self.rr_action_gen.regen_actions()
        self.current_active_SNP = SNPType.RANDOM_ROTATOR
        self.scene_navigator.navigate_to_goal()
        self.current_active_SNP = SNPType.NONE

    def store_directed_door(self, whole_img, door_img, room_from):
        """
        Take the current image and send it to server to store as an embedding so that we can follow this door using
        the DirDoor SNP. If we loose sight of the door, then we can use this embedding to detect if we're seeing the
        right door again.

        Args:

        :param door_img:
        :return:

        Returns:
            success flag or None if error
        """
        assert(not self.is_room_nonsense(room_from))
        # Serialize the images
        whole_img_stacked = np.stack([whole_img])
        door_img_stacked = np.stack([door_img])
        data = {
            'shape_w': whole_img_stacked.shape,
            'dtype_w': str(whole_img_stacked.dtype),
            'bytes_w': whole_img_stacked.tobytes(),
            'shape_d': door_img_stacked.shape,
            'dtype_d': str(door_img_stacked.dtype),
            'bytes_d': door_img_stacked.tobytes(),
            'room_from': room_from.name,
            'action': "store_directed_door",
            'module': "path_comparator"
        }

        ## debug
        self.dir_doors_stored += 1
        path_id = "dirdoor"
        os.makedirs(path_id, exist_ok=True)
        cv2.imwrite(os.path.join(path_id, str(self.dir_doors_stored) + ".png"), np.array(door_img))
        cv2.imwrite(os.path.join(path_id, str(self.dir_doors_stored) + "w.png"), np.array(whole_img))
        ## /debug

        # Send request
        self.llm_socket.send_pyobj(data)

        # Wait for response (this BLOCKS until Jetson replies)
        try:
            response = self.llm_socket.recv_pyobj()
            return response
        except zmq.ZMQError as e:
            print(f"Error receiving response: {e}")
            return None

    def complete_directed_door(self, room_to):
        '''
        Complete the currently stored and active directed door and turn it into a door transition by storing the new room_to parameter (room_from is already there)
        :param room_to:
        :return:
        '''
        data = {
            'action': "complete_directed_door",
            'module': "path_comparator",
            'room_to': room_to.name
        }

        # Send request
        self.llm_socket.send_pyobj(data)

        # Wait for response (this BLOCKS until Jetson replies)
        try:
            response = self.llm_socket.recv_pyobj()
            return response
        except zmq.ZMQError as e:
            print(f"Error receiving response at complete_directed_door: {e}")
            return None

    def clear_incomplete_directed_doors(self):
        data = {
            'action': "clear_incomplete_directed_doors",
            'module': "path_comparator"
        }

        # Send request
        self.llm_socket.send_pyobj(data)

        # Wait for response (this BLOCKS until Jetson replies)
        try:
            response = self.llm_socket.recv_pyobj()
            return response
        except zmq.ZMQError as e:
            print(f"Error receiving response at clear_incomplete_directed_doors: {e}")
            return None

    def is_this_selected_directed_door(self, whole_img, door_img):
        res = self.qry_directed_door(whole_img, door_img, complete_only=False) # complete_only = False because we want to query currently directed door
        ret_val = False
        # if res is None: return False
        # if not res['success']: return False
        # res = res['qry_results']
        # if len(res) < 1: return False
        # if res[0]['similarity'] < 0.8: return False
        if (res is not None and res['success']
                and len(res['qry_results']) > 0
                and res['qry_results'][0]['similarity'] >= 0.7
                and res['qry_results'][0]['similarity_d'] >= 0.7):
            ret_val = True
        if len(res['qry_results']) > 0:
            print(f"DDR Image analysis: {ret_val} {res['qry_results'][0]}")
        else:
            print(f"DDR Image analysis: {ret_val} {res}")

        return ret_val

    def qry_directed_door(self, whole_img, door_img, complete_only=True):
        """
        Send a collection of images, representing a door entrance, to server and get back results of similar doors if any.

        Args:
            whole_img: numpy array (x, H, W, C) in BGR order (typical from OpenCV/AI2-THOR)
            door_img: just the door image - extracted from the original image using the bounding box
            complete_only: Whether we want to query complete door transitions (True) or current DirectedDoor registered door (False).

        Returns:
            success flag or None if error
        """
        # Serialize the images
        whole_img_stacked = np.stack([whole_img])
        door_img_stacked = np.stack([door_img])
        data = {
            'shape_w': whole_img_stacked.shape,
            'dtype_w': str(whole_img_stacked.dtype),
            'bytes_w': whole_img_stacked.tobytes(),
            'shape_d': door_img_stacked.shape,
            'dtype_d': str(door_img_stacked.dtype),
            'bytes_d': door_img_stacked.tobytes(),
            'complete_only': complete_only,
            'action': "qry_directed_door",
            'module': "path_comparator"
        }

        # Send request
        self.llm_socket.send_pyobj(data)

        # Wait for response (this BLOCKS until Jetson replies)
        try:
            response = self.llm_socket.recv_pyobj()
            return response
        except zmq.ZMQError as e:
            print(f"Error receiving response: {e}")
            return None

    def clear_all_directed_doors_in_db(self):
        data = {
            'action': "clear_all_directed_doors",
            'module': "path_comparator"
        }

        # Send request
        self.llm_socket.send_pyobj(data)

        # Wait for response (this BLOCKS until Jetson replies)
        try:
            response = self.llm_socket.recv_pyobj()
            return response
        except zmq.ZMQError as e:
            print(f"Error receiving response at clear_all_directed_doors_in_db: {e}")
            return None

    def store_door_images_of_transition(self, door_pics_infos_to_store, room_from, room_to, source_snp = "DR"):
        """
        Store images of the actual doors when transiting from one room to another.
        Serializes each cropped image into its own byte block to handle varying dimensions.

        :param door_imgs: images of doors only for fast ID later
        :param room_from:
        :param room_to:
        :return:
        """
        serialized_pics = []
        door_bboxes_to_store = []

        #print("AE: door_pics_infos_to_store: ", door_pics_infos_to_store)

        for item in door_pics_infos_to_store:
            pil_img = item[0]
            bbox = item[1]

            # 1. Convert the PIL Image into a NumPy array (handling RGB/BGR properly)
            img_np = np.array(pil_img)
            #img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
            img_bgr = img_np

            # 2. Compress the individual frame into a JPEG memory buffer
            success, encoded_img = cv2.imencode('.jpg', img_bgr)
            if success:
                # Store the raw binary bytes, its unique shape, and its bounding box bounds
                serialized_pics.append({
                    'bytes': img_np.tobytes(),
                    'shape': img_bgr.shape,  # (H, W, C)
                    'dtype': str(img_bgr.dtype)
                })
                door_bboxes_to_store.append(bbox)

        # Construct the network structure payload
        data = {
            'door_pics': serialized_pics,
            'room_from': room_from.name,
            'room_to': room_to.name,
            'source_snp': source_snp,
            'door_bboxes': door_bboxes_to_store,
            'action': "store_door_pics_of_transition",
            'module': "path_comparator"
        }

        ## debug - Keeping your exact diagnostic loop working smoothly
        path_id = room_from.name + "_to_" + room_to.name + "_" + str(self.door_transitions_stored) + "_DOORPICS"
        os.makedirs(path_id, exist_ok=True)
        print(f"STORING {len(serialized_pics)} door pics. shapes: ", [item['shape'] for item in data['door_pics']], " source_snp: ", source_snp)

        for cnt, item in enumerate(door_pics_infos_to_store, 1):
            img_np = np.array(item[0])
            #img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
            img_bgr = img_np
            cv2.imwrite(os.path.join(path_id, f"{cnt}.png"), img_bgr)
            print("AE: storing ", cnt, ' ', path_id)
        ## /debug

        # Send serialized object structure over ZMQ
        self.llm_socket.send_pyobj(data)

        try:
            response = self.llm_socket.recv_pyobj()
            return response
        except zmq.ZMQError as e:
            print(f"Error receiving response: {e}")
            return None

    def qry_door_pics_of_transition(self, door_img, source_snp = "DR"):
        door_img = np.stack([door_img])

        # Serialize the images
        data = {
            'shape': door_img.shape,
            'dtype': str(door_img.dtype),
            'bytes': door_img.tobytes(),
            'action': "qry_door_pics_of_transition",
            'source_snp': source_snp,
            'module': "path_comparator"
        }

        # Send request
        self.llm_socket.send_pyobj(data)

        # Wait for response (this BLOCKS until Jetson replies)
        try:
            response = self.llm_socket.recv_pyobj()
            return response
        except zmq.ZMQError as e:
            print(f"Error receiving response: {e}")
            return None

    def store_door_transition(self, path_imgs, room_from, room_to, early_or_late = False):
        """
        Send an a collection of images, representing a door entrance, to server.

        Args:

        :param path_imgs:
        :param room_from:
        :param room_to:
        :param early_or_late: is this an early (door still quite far) or late (already going through) VPR for a door transition. Now defunct parameter
        :return:

        Returns:
            success flag or None if error
        """
        # Serialize the images
        data = {
            'shape': path_imgs.shape,
            'dtype': str(path_imgs.dtype),
            'bytes': path_imgs.tobytes(),
            'room_from': room_from.name,
            'room_to': room_to.name,
            'early_or_late': early_or_late,
            'action': "store_door_transition",
            'module': "path_comparator"
        }

        ## debug
        self.door_transitions_stored += 1
        path_id = room_from.name + "_to_" + room_to.name + "_" + str(self.door_transitions_stored)# + "_" + ('EARLY' if early_or_late else 'IMM')
        os.makedirs(path_id, exist_ok=True)
        cnt = 0
        #print("STORING ", len(path_imgs), " images. early_or_late = ", early_or_late)
        for img in path_imgs:
            cnt += 1
            cv2.imwrite(os.path.join(path_id, str(cnt) + ".png"), img)
        ## /debug

        # Send request
        self.llm_socket.send_pyobj(data)

        # Wait for response (this BLOCKS until Jetson replies)
        try:
            response = self.llm_socket.recv_pyobj()
            return response
        except zmq.ZMQError as e:
            print(f"Error receiving response: {e}")
            return None

    def qry_door_transition(self, path_imgs):
        """
        Send a collection of images, representing a door entrance, to server and get back results of similar doors if any.

        Args:
            image_np: numpy array (x, H, W, C) in BGR order (typical from OpenCV/AI2-THOR)

        Returns:
            success flag or None if error
        """
        # Serialize the images
        data = {
            'shape': path_imgs.shape,
            'dtype': str(path_imgs.dtype),
            'bytes': path_imgs.tobytes(),
            'action': "qry_door_transition",
            'module': "path_comparator"
        }

        # Send request
        self.llm_socket.send_pyobj(data)

        # Wait for response (this BLOCKS until Jetson replies)
        try:
            response = self.llm_socket.recv_pyobj()
            return response
        except zmq.ZMQError as e:
            print(f"Error receiving response: {e}")
            return None

    def crop_bbox_from_pil(self, pil_image, bbox):
        """
        Crops an image segment (usually a door) out of a PIL Image instance.

        Args:
            pil_image: PIL.Image object
            bbox: Flat list [xmin, ymin, xmax, ymax]
        Returns:
            cropped_pil_image: A new cropped PIL Image object
        """
        # Unpack and cast to integers
        xmin, ymin, xmax, ymax = map(int, bbox)

        # PIL handles boundary safety internally, returning blank space if out-of-bounds
        cropped_pil_image = pil_image.crop((xmin, ymin, xmax, ymax))

        return cropped_pil_image

    def detect_objects_in_image(self, img):
        """
        Send a collection of images, representing a reference path, to server.

        Args:
            image_np: numpy array (x, H, W, C) in BGR order (typical from OpenCV/AI2-THOR)

        Returns:
            success flag or None if error
        """
        # Serialize the images
        data = {
            'shape': img.shape,
            'dtype': str(img.dtype),
            'bytes': img.tobytes(),
            'action': "detect_objects_in_image",
            'module': "yolo_object_detector"
        }

        # Send request
        self.llm_socket.send_pyobj(data)

        # Wait for response (this BLOCKS until Jetson replies)
        try:
            response = self.llm_socket.recv_pyobj()
            return response
        except zmq.ZMQError as e:
            print(f"Error receiving response: {e}")
            return None

    def classify_room_by_this_object_set_and_pic(self, obj_set = None, img_bytes = None):
        data = {
            'shape': img_bytes.shape,
            'dtype': str(img_bytes.dtype),
            'bytes': img_bytes.tobytes(),
            'obj_set': obj_set,
            'action': 'classify_room_by_this_object_set_and_pic',
            'module': 'llm_decisions'
        }

        # Send request
        self.llm_socket.send_pyobj(data)

        # Wait for response (this BLOCKS until Jetson replies)
        try:
            response = self.llm_socket.recv_pyobj()
            return response
        except zmq.ZMQError as e:
            print(f"Error receiving response: {e}")
            return None

    def quick_classify_room_by_this_object_set(self, obj_set = None):
        data = {
            'obj_set': obj_set,
            'action': 'quick_classify_room_by_this_object_set',
            'module': 'llm_decisions'
        }

        # Send request
        self.llm_socket.send_pyobj(data)

        # Wait for response (this BLOCKS until Jetson replies)
        try:
            response = self.llm_socket.recv_pyobj()
            #print("AE: RD rsp: ", obj_set, " == ", response)
            return response
        except zmq.ZMQError as e:
            print(f"Error receiving response: {e}")
            return None

    def run_agent_tick(self):
        """Call this from a separate thread."""
        # 1. If there's an active queued command (like a remedy), run it first
        if self.remedy_commands:
            next_command = self.remedy_commands.popleft()
        # 2. Otherwise, continue standard routine behaviors
        elif self.main_commands:
            next_command = self.main_commands.popleft()
        else:
            next_command = None

        if next_command is not None:
            next_command()  # Executes natively on spawned thread
            return True
        else:
            return False

        # sleep

    def add_main_command(self, command):
        self.main_commands.append(command)

    def do_work(self):
        cmd_cnt = 0
        # do run_agent_tick until no more commands left to do
        while (self.run_agent_tick()):
            cmd_cnt += 1
            print("AE: end of command ", cmd_cnt)

        print("AE: All work complete")

def extract_number(filename):
    # Extract the number from the filename (assuming it's the step count)
    # This regex looks for digits at the beginning, end, or between non-digits
    numbers = re.findall(r'\d+', filename)
    return int(numbers[-1]) if numbers else 0

def load_images(path):
    imgs_path = glob.glob(path)
    imgs_path = sorted(imgs_path, key=extract_number)
    pil_images = [Image.open(fname).convert('RGB') for fname in imgs_path]
    return pil_images

def load_path(base_dir):
    return np.stack(load_images(base_dir + "/*.png"))

if __name__ == "__main__":
    # Create agent and connect to Jetson
    agent = SemanticNavigationClient(jetson_ip="192.168.0.109", habitat_id=858)

    # # Object detection in an image
    # pil_image = Image.open("/home/hp20024/robotics/latent_planning/dreamerv3/scene_pics/8.png")
    # img_array = np.stack([pil_image], axis = 0)
    # obj_det_res = agent.detect_objects_in_image(img_array)
    # det_objs = set(obj_det_res['item_names'])
    # print("AE: det objs: ", det_objs)
    #
    # # Room type inference from a set of objects and/or an image
    # print("AE: room type: ", agent.classify_room_by_this_object_set_and_pic(obj_set=det_objs, img_bytes = img_array))
    #
    # # Embedding of a path
    # ref_path1 = load_path("/home/hp20024/robotics/latent_planning/snp_dreamerv3/ai2_thor_model_training_src/thortils/scripts/1")

    # #agent.scene_navigator.process_habitat(10)
    # agent.go_to_room_centre()
    # print("While going to RC, I saw: ", agent.objs_in_current_room)
    # print(agent.classify_room_by_this_object_set_and_pic(agent.objs_in_current_room, np.stack([agent.rc_action_gen.last_image_large], axis=0)))
    #
    # agent.reset_seen_objs()
    # agent.scene_navigator.load_next_placement()
    # agent.go_to_room_centre()
    # print("While going to RC, I saw: ", agent.objs_in_current_room)
    # print(agent.classify_room_by_this_object_set_and_pic(agent.objs_in_current_room,
    #                                                      np.stack([agent.rc_action_gen.last_image_large], axis=0)))

    agent.reset_seen_objs()
    rooms_to_traverse = 10
    #agent.add_main_command(agent.go_to_room_centre)
    for i in range(rooms_to_traverse):
        #agent.add_main_command(agent.go_to_room_centre)
        #agent.do_random_rotation()
        agent.add_main_command(agent.go_to_perimeter_of_room)
        agent.add_main_command(agent.go_straight_to_boundary)
        agent.add_main_command(agent.go_to_next_room_directed)
        #agent.do_random_rotation()
        #agent.add_main_command(agent.go_to_next_room)
        #agent.do_random_rotation()

    agent.do_work()