from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
from .base_dataset import BaseDataset


class NewBasketball(BaseDataset):
    num_classes_1 = 2
    num_classes_2 = 2

    def __init__(self, opt, mode):
        assert opt.split == 1, "We use only the first split of NewBasketball"
        self.ROOT_DATASET_PATH = os.path.join(opt.root_dir,'data/newbasketball_v1_v2')
        pkl_filename = 'v1_v2_HMC_V0.pkl'
        super(NewBasketball, self).__init__(opt, mode, self.ROOT_DATASET_PATH, pkl_filename)

    def imagefile(self, v, i):
        return os.path.join(self.ROOT_DATASET_PATH, v, '{:0>5}.jpg'.format(i))

    def flowfile(self, v, i):
        return os.path.join(self.ROOT_DATASET_PATH, v, '{:0>5}.jpg'.format(i))
