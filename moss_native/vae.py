"""FP32 small and full FLUX.2 autoencoders for the exact MOSS VAE contract (NHWC internally)."""
import numpy as np
import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten
from .tensor_io import TensorSource
from .vae_layout import inspect_layout


class Resnet(nn.Module):
    def __init__(self, inp, out, groups):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups,inp,eps=1e-6,pytorch_compatible=True)
        self.conv1 = nn.Conv2d(inp,out,3,padding=1)
        self.norm2 = nn.GroupNorm(groups,out,eps=1e-6,pytorch_compatible=True)
        self.conv2 = nn.Conv2d(out,out,3,padding=1)
        self.conv_shortcut = nn.Conv2d(inp,out,1) if inp!=out else None

    def __call__(self,x):
        residual = self.conv_shortcut(x) if self.conv_shortcut is not None else x
        return residual+self.conv2(nn.silu(self.norm2(self.conv1(nn.silu(self.norm1(x))))))


class Attention(nn.Module):
    def __init__(self,channels,groups):
        super().__init__()
        self.group_norm=nn.GroupNorm(groups,channels,eps=1e-6,pytorch_compatible=True)
        self.to_q,self.to_k,self.to_v=(nn.Linear(channels,channels) for _ in range(3))
        self.to_out=[nn.Linear(channels,channels)]

    def __call__(self,x):
        b,h,w,c=x.shape
        y=self.group_norm(x).reshape(b,h*w,c)
        q,k,v=(layer(y)[:,None] for layer in (self.to_q,self.to_k,self.to_v))
        y=mx.fast.scaled_dot_product_attention(q,k,v,scale=c**-.5)[:,0]
        return x+self.to_out[0](y).reshape(b,h,w,c)


class Mid(nn.Module):
    def __init__(self,c,g):
        super().__init__()
        self.resnets=[Resnet(c,c,g),Resnet(c,c,g)]
        self.attentions=[Attention(c,g)]

    def __call__(self,x):
        return self.resnets[1](self.attentions[0](self.resnets[0](x)))


class Upsample(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.conv=nn.Conv2d(c,c,3,padding=1)

    def __call__(self,x):
        return self.conv(mx.repeat(mx.repeat(x,2,axis=1),2,axis=2))


class Up(nn.Module):
    def __init__(self,inp,out,g,upsample,layers):
        super().__init__()
        self.resnets=[Resnet(inp if i==0 else out,out,g) for i in range(layers+1)]
        self.upsamplers=[Upsample(out)] if upsample else []

    def __call__(self,x):
        for layer in self.resnets+self.upsamplers:
            x=layer(x)
            mx.eval(x)
        return x


class Decoder(nn.Module):
    def __init__(self,widths=(96,192,384,384),latent_channels=32,groups=32,layers=2):
        super().__init__()
        self.conv_in=nn.Conv2d(latent_channels,widths[-1],3,padding=1)
        self.mid_block=Mid(widths[-1],groups)
        rev=list(reversed(widths))
        self.up_blocks=[Up(rev[max(0,i-1)],out,groups,i<len(rev)-1,layers) for i,out in enumerate(rev)]
        self.conv_norm_out=nn.GroupNorm(groups,widths[0],eps=1e-6,pytorch_compatible=True)
        self.conv_out=nn.Conv2d(widths[0],3,3,padding=1)

    def __call__(self,x):
        x=self.mid_block(self.conv_in(x))
        for block in self.up_blocks:
            x=block(x)
        return self.conv_out(nn.silu(self.conv_norm_out(x)))


def unpatchify(z):
    if z.ndim!=4 or z.shape[1]%4:
        raise ValueError('VAE packed latent must be BCHW with four-way channels')
    b,c,h,w=z.shape
    return z.reshape(b,c//4,2,2,h,w).transpose(0,1,4,2,5,3).reshape(b,c//4,2*h,2*w)


class SmallVAE(nn.Module):
    def __init__(self,widths=(96,192,384,384),latent_channels=32,groups=32,layers=2):
        super().__init__()
        self.decoder=Decoder(widths,latent_channels,groups,layers)
        self.post_quant_conv=nn.Conv2d(latent_channels,latent_channels,1)
        self.bn={'running_mean':mx.zeros((4*latent_channels,)), 'running_var':mx.ones((4*latent_channels,))}

    def decode(self,z):
        z=self.post_quant_conv(z.transpose(0,2,3,1).astype(mx.float32))
        return self.decoder(z).transpose(0,3,1,2)

    def decode_packed(self,z):
        z=z.astype(mx.float32)
        z=z*mx.sqrt(self.bn['running_var'][None,:,None,None]+1e-4)+self.bn['running_mean'][None,:,None,None]
        return self.decode(unpatchify(z))


def decode_packed_tiled(model, packed, tile_size, overlap):
    from sdmlx_qwen_native.models.common.vae.vae_tiler import VAETiler
    # The shared spatial tiler expects a frame axis. Its size/overlap are in pixels.
    overlap = min(overlap, tile_size // 2)
    def decode_frame(tile):
        return model.decode_packed(tile[:, :, 0])[:, :, None]
    images = [
        VAETiler.decode_image_tiled(latent=packed[i:i+1, :, None], decode_fn=decode_frame,
                                    tile_size=(tile_size, tile_size), tile_overlap=(overlap, overlap),
                                    spatial_scale=16)
        for i in range(packed.shape[0])
    ]
    return mx.concatenate(images, axis=0)


class Downsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2)

    def __call__(self, x):
        return self.conv(mx.pad(x, ((0, 0), (0, 1), (0, 1), (0, 0))))


class Down(nn.Module):
    def __init__(self, inp, out, groups, layers, downsample):
        super().__init__()
        self.resnets = [Resnet(inp if i == 0 else out, out, groups) for i in range(layers)]
        self.downsamplers = [Downsample(out)] if downsample else []

    def __call__(self, x):
        for layer in self.resnets + self.downsamplers:
            x = layer(x)
            mx.eval(x)
        return x


class Encoder(nn.Module):
    def __init__(self, widths, channels, groups, layers):
        super().__init__()
        self.conv_in = nn.Conv2d(3, widths[0], 3, padding=1)
        self.down_blocks = [Down(widths[max(i-1, 0)], w, groups, layers, i < len(widths)-1)
                            for i, w in enumerate(widths)]
        self.mid_block = Mid(widths[-1], groups)
        self.conv_norm_out = nn.GroupNorm(groups, widths[-1], eps=1e-6, pytorch_compatible=True)
        self.conv_out = nn.Conv2d(widths[-1], 2*channels, 3, padding=1)

    def __call__(self, x):
        x = self.conv_in(x)
        for block in self.down_blocks:
            x = block(x)
        return self.conv_out(nn.silu(self.conv_norm_out(self.mid_block(x))))


class SmallEncoder(nn.Module):
    def __init__(self, widths=(128, 256, 512, 512), channels=32, groups=32, layers=2):
        super().__init__()
        self.encoder = Encoder(widths, channels, groups, layers)
        self.quant_conv = nn.Conv2d(2*channels, 2*channels, 1)
        self.bn = {'running_mean': mx.zeros((4*channels,)), 'running_var': mx.ones((4*channels,))}

    def __call__(self, pixels):
        moments = self.quant_conv(self.encoder(pixels * 2 - 1))
        mean, _ = mx.split(moments, 2, axis=-1)
        b, h, w, c = mean.shape
        packed = mean.reshape(b,h//2,2,w//2,2,c).transpose(0,5,2,4,1,3).reshape(b,4*c,h//2,w//2)
        return ((packed - self.bn['running_mean'][None,:,None,None])
                * mx.rsqrt(self.bn['running_var'][None,:,None,None] + 1e-4))


def load_vae(path, *, encode=False):
    source=TensorSource(path,stem='diffusion_pytorch_model')
    width, sources = inspect_layout(source.header)
    model = SmallEncoder() if encode else SmallVAE(widths=(width, 2*width, 4*width, 4*width))
    expected = dict(tree_flatten(model.parameters()))
    for k,v in expected.items():
        value=source.tensor(sources[k]).astype(mx.float32)
        if len(v.shape)==2 and value.ndim==4 and value.shape[2:]==(1,1):
            value=value.reshape(*value.shape[:2])
        if value.ndim==4:
            value=value.transpose(0,2,3,1)
        if value.shape!=v.shape:
            raise ValueError(f'VAE shape mismatch: {k}')
        model.load_weights([(k,value)],strict=False)
    mx.eval(model.parameters())
    return model
