from torch.utils.data import Dataset
import os.path as path
import pandas as pd
from PIL import Image
import os
from torchvision import transforms
import torchvision.datasets
import torch
import random

def transformation(size, mask=False):
  if isinstance(size, int):
    size = [size, size]

  if mask:
    return transforms.Compose([
      transforms.Resize(size=size, interpolation=transforms.InterpolationMode.NEAREST),
      transforms.ToTensor(),
      transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
  else:
    return transforms.Compose([
      transforms.Resize(size=size),
      transforms.ToTensor(),
      transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

def do_Hflip(image):
    return transforms.functional.hflip(image)
    
def do_Jitter(image, jitter_params):
    jitter = transforms.ColorJitter(**jitter_params)
    return jitter(image)
  
#####################################################################################################################################################

class multi_MNIST(Dataset):
  def __init__(self,
               root='/work1/wshah/aarrabi/data',
               size=[32,32],
               mode='train',
               return_label=False,
               channel_first=False,
               modality=4,
               preprocess=None,
               num_negative_samples=4):
    super().__init__()

    self.channel_first = channel_first 
    if mode=='train':
      train_flag = True
    else:
      train_flag=False
    self.return_label = return_label
    self.MNIST = torchvision.datasets.MNIST(train=train_flag, root=root)
    self.channel_first = channel_first
    
    self.data_dir = path.join(root, 'PolyMNIST', 'MMNIST', mode)
    self.image_list = os.listdir(f'{self.data_dir}/m{modality}')
    if preprocess != None:
      self.image_transformation = preprocess
    self.return_label = return_label
    self.modality = modality
    
    labeled_samples = {}
    for label in range(10):
      labeled_samples[label] = [x for x in self.image_list if f".{label}." in x]
    self.labeled_samples = labeled_samples

    self.num_negative_samples = num_negative_samples
    self.labels_list = list(range(10))
    
  def __len__(self):
    return len(self.MNIST)
  
  def __getitem__(self, index):
    images = []
    image, label = self.MNIST.__getitem__(index)
    image = image.convert('RGB')
    image = self.image_transformation(image)
    if not(self.channel_first):
      image = image.permute(1,2,0)
    images.append(image)

    sample = self.labeled_samples[label][np.random.randint(len(self.labeled_samples[label]))] #ay sample mn nafs el label
    images.append(self.image_transformation(Image.open(f'{self.data_dir}/m{self.modality}/{sample}', 'r').convert('RGB')))
    if not(self.channel_first):
      images[-1] = images[-1].permute(1,2,0)

    # negative samples
    negative_samples = []
    for sample_idx in range(self.num_negative_samples):
      negative_label = random.sample(self.labels_list, 1)[0]
      while negative_label == label:
        negative_label = random.sample(self.labels_list, 1)[0]
      sample = self.labeled_samples[negative_label][np.random.randint(len(self.labeled_samples[negative_label]))] #ay sample msh mn nafs el label
      if not(self.channel_first):
        negative_samples.append(self.image_transformation(Image.open(f'{self.data_dir}/m{self.modality}/{sample}', 'r').convert('RGB')).permute(1,2,0))
      else:
        negative_samples.append(self.image_transformation(Image.open(f'{self.data_dir}/m{self.modality}/{sample}', 'r').convert('RGB')))

    if not(self.channel_first):
      return torch.cat(images, axis=-1), torch.cat(negative_samples, axis=-1), label
    else:
      return torch.cat(images, axis=0), torch.cat(negative_samples, axis=0), label
    
#####################################################################################################################################################

class MNIST(Dataset):
  def __init__(self,
               root='/work1/wshah/aarrabi/data',
               size=[32,32],
               mode='train',
               return_label = False,
               channel_first=False):
    super().__init__()

    self.channel_first = channel_first 
    
    if mode=='train':
      train_flag = True
    else:
      train_flag=False

    self.return_label = return_label

    self.MNIST = torchvision.datasets.MNIST(train=train_flag, root=root)
    self.transformation = transforms.Compose([transforms.Resize(size=size), transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])

  def __len__(self):
    return len(self.MNIST)
  
  def __getitem__(self, index):
    image, label = self.MNIST.__getitem__(index)
    image = image.convert('RGB')
    image = self.transformation(image)

    if not(self.channel_first):
      image = image.permute(1,2,0)
    
    if self.return_label:
      return image, label
    else:
      return image
  
 #####################################################################################################################################################

class PolyMNIST(Dataset):
  def __init__(self,
               root='/work1/wshah/aarrabi/data',
               mode='train',
               augmentation=False,
               modality=0,
               size=[32,32],
               return_label=False,
               channel_first=False,
               preprocess = None,
               negative_samples=None):
    super().__init__()

    self.channel_first = channel_first
    self.data_dir = path.join(root, 'PolyMNIST', 'MMNIST', mode)
    
    if isinstance(modality, list):
      self.image_list = os.listdir(f'{self.data_dir}/m{modality[0]}')
    else:
      self.image_list = os.listdir(f'{self.data_dir}/m{modality}')

    if preprocess != None:
      self.image_transformation = preprocess
    else:
      self.image_transformation = transformation(size, augmentation)
    
    self.return_label = return_label
    self.modality = modality
    self.negative_samples = negative_samples

  def __getitem__(self, index):
    sample = self.image_list[index]
    label = int(sample.split('.')[1])

    if isinstance(self.modality, list):
      images = []
      for modality in self.modality:
          images.append(self.image_transformation(Image.open(f'{self.data_dir}/m{modality}/{sample}', 'r').convert('RGB')))
      if self.return_label:
        return torch.cat(images, axis=0), label
      else:
        return torch.cat(images, axis=0)
    
    image = Image.open(f'{self.data_dir}/m{self.modality}/{sample}', 'r').convert('RGB')
    image = self.image_transformation(image)
    if not(self.channel_first):
      image = image.permute(1,2,0)
      
    if self.return_label:
      return image, label
    else:
      return image
  
  def __len__(self):
    return len(self.image_list)
  
#####################################################################################################################################################

class CelebAmaskHQ(Dataset):
  def __init__(self, 
               root='/netfiles/vaillab/aarrabi', 
               mode='train',
               augmentation=False,
               modality='image',
               face_size=[256, 256],
               mask_size=[256, 256],
               channel_first=False,
               num_samples=None,
               transformation_=None
               ):
    super().__init__()

    self.channel_first = channel_first
    self.data_dir = path.join(root, 'CelebAMask-HQ')
    self.modality = modality
    self.image_list = pd.read_csv(f'{self.data_dir}/{mode}.csv')['idx'].to_list()
    if num_samples is not None:
      self.image_list = random.sample(self.image_list, k=num_samples)

    self.augmentation = augmentation   

    if transformation_ is not None:
      self.image_transformation = transformation_
      self.mask_transformation = transformation_
    else: 
      self.image_transformation = transformation(face_size, mask=False)
      self.mask_transformation = transformation(mask_size, mask=True)

    self.modality_dict = {'image': 'CelebA-HQ-img',
                          'mask_color': 'CelebAMask-HQ-mask-color',
                          'mask_binary': 'CelebAMask-HQ-mask-binary'}
    
  def __getitem__(self, index):
    sample = self.image_list[index]

    do_flip = self.augmentation and random.random() < 0.3
    if self.augmentation and random.random() < 0.3:
      jitter_params = {"brightness": 0.2, "contrast": 0.2, "saturation": 0.2, "hue": 0.1}
    else:
      jitter_params = None

    if isinstance(self.modality, list):
      images = []
      for modality_ in self.modality:
        if modality_ == "image":
          img = Image.open(f'{self.data_dir}/{self.modality_dict[modality_]}/{sample}.jpg', 'r').convert('RGB')
        else:
          img = Image.open(f'{self.data_dir}/{self.modality_dict[modality_]}/{sample}.png', 'r').convert('RGB')
        
        if do_flip:
          img = do_Hflip(img)
        if modality_ == "image":
          if jitter_params:
            img = do_Jitter(img, jitter_params)
        
        if modality_ == "image":
          img = self.image_transformation(img)
        else:
          img = self.mask_transformation(img)
        
        images.append(img)
      
      if not(self.channel_first):
        images = [image_.permute(1,2,0) for image_ in images]
        return images, sample
      
      return images, sample
    
    else:
      if self.modality == 'image':
        image = Image.open(f'{self.data_dir}/CelebA-HQ-img/{sample}.jpg', 'r').convert('RGB')
      elif self.modality == 'mask_color':
        image = Image.open(f'{self.data_dir}/CelebAMask-HQ-mask-color/{sample}.png', 'r').convert('RGB')
      elif self.modality == 'mask_binary':
        image = Image.open(f'{self.data_dir}/CelebAMask-HQ-mask-binary/{sample}.png', 'r').convert('RGB')
      
      if do_flip:
        image = do_Hflip(image)
      if self.modality == "image":
        if jitter_params:
          image = do_Jitter(image, jitter_params)
        
      image = self.image_transformation(image)
      if not(self.channel_first):
        image = image.permute(1,2,0)
      return image, sample
    
  def __len__(self):
    return len(self.image_list)
  