import torch
import numpy
# in pytorch everything is tensor
# tensor can be on any dimension in it
if torch.cuda.is_available():
    device=torch.device()
    x=torch.ones(5,device=device)
    y=torch.ones(5)
    y=y.to(device)
    z=x+y # now this will happen on gpu
    z=z.numpy() # this will give error cause like numpy can only handle the cpu array so we have to give it make it back to cpu
    z=z.to("cpu")




x=torch.empty(2,3)  # in this .empty(size) like 2,3 or 2,3,4 just pass it with the commmas

#print(x)

y=torch.rand(3,4) # to intilaze it with random values
print(y)
# torch.zeros and torch.ones also work

y=torch.ones(3,2,dtype=torch.float16); # you can mention all the types like this
print(y)
print(y.size())

# yeah all of these work

# now operations
x=torch.rand(2,2)
y=torch.rand(2,2)

z=x+y
z1=torch.add(x,y)
y.add_(x) # inplace additon
# in pytorch every finction that has a trailing underscore will do inplace 
print()
# all of these are the element wise 
z2=torch.mul(x,y)
z2=torch.sub(x,y) # x-y
z3=torch.div(x,y) # x/y 
# for inplace 
y.mul_(x)
y.sub_(x)


# sliciing operations
print(x[:,0]) # all the rows and col 0
print(x[1,: ]) # 1st row all the col
print(x[1,1].item()) # use .item to just get the value but only use it when you only have one value in the tesnor


# Now reshaping a tensor


x=torch.rand(4,4)
y=x.view(16) # this will reshape the no of elements must be same while reshaping

print(y) 
# but now if you dont know the dimension but you know the thing
y=x.view(-1,8) # -1 the ptorch will automatically figure out the thing and then we can just do but it should be divisble
print(y.size())
print(y)

# converting numpy to torch and vice versa 

a=torch.ones(5)
print(a)
b=a.numpy()
print(type(b))

# now one more important thing that is 
# if tensor is on CPU then both objects (numpy and torch one ) will share the same place 

a=numpy.ones(5)
print(a)
b=torch.from_numpy(a) # the default data type that it will put is float64
print(b)

# Still on CPU share the same thing
# often this happens

x=torch.ones(5,requires_grad=True) # this tells the program that you might need to calucate the gradient of this tensor later on
# so this is better
print(x)

