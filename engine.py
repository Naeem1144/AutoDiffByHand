import math

class Value:
    def __init__(self, data, _children=(), _op=()):
        self.data = data
        self.grad = 0.0
        self._prev = set(_children)
        self._op = _op
        self._backward = lambda:None

    def __mul__(self, other):
        other=other if isinstance(other, Value) else Value(other)
        out=Value(data=self.data*other.data, _children=(self, other), _op="*")

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward=_backward
        return out

    def __add__(self, other):
        other=other if isinstance(other, Value) else Value(other)
        out=Value(data=self.data+other.data, _children=(self, other), _op="+")

        def _backward():
            self.grad += out.grad
            other.grad += out.grad
           
        out._backward=_backward
       
        return out

    def __sub__(self, other):
        other=other if isinstance(other, Value) else Value(other)
        out=Value(data=self.data-other.data, _children=(self, other), _op="-")

        def _backward():
             self.grad += out.grad
             other.grad += (-out.grad)
            
        out._backward=_backward
        
        return out

    def __truediv__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data / other.data, (self, other), "/")
    
        def _backward():
            self.grad += out.grad * (1.0 / other.data)
            other.grad += out.grad * (-self.data / (other.data ** 2))
    
        out._backward = _backward
        return out

    def relu(self):
        out = Value(0 if self.data < 0 else self.data, (self,), 'ReLU')

        def _backward():
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward

        return out

    def exp(self):
        out = Value(math.exp(self.data), (self,), 'exp')
    
        def _backward():
            self.grad += out.data * out.grad
    
        out._backward = _backward
        return out

    def __pow__(self, other):
        if not isinstance(other, Value):
            c = other
            out = Value(self.data ** c, (self,), f'**{c}')
    
            def _backward():
                self.grad += (c * self.data ** (c - 1)) * out.grad
    
            out._backward = _backward
            return out
    
        else:
            out = Value(self.data ** other.data, (self, other), '**')
    
            def _backward():
                self.grad += (other.data * self.data ** (other.data - 1)) * out.grad
    
                if self.data > 0:
                    other.grad += (out.data * math.log(self.data)) * out.grad
    
            out._backward = _backward
            return out
    
    def __rpow__(self, other):
        return Value(other) ** self

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rtruediv__(self, other):
        return Value(other) / self

    def __rsub__(self, other):
        return Value(other) - self

    def __neg__(self):
        return self * -1
    
    def backward(self):
        topo = []
        visited = set()
        stack = [(self, False)]
    
        while stack:
            node, processed = stack.pop()
    
            if node in visited:
                continue
    
            if processed:
                visited.add(node)
                topo.append(node)
            else:
                stack.append((node, True))
                for child in node._prev:
                    if child not in visited:
                        stack.append((child, False))
    
        self.grad = 1.0
    
        for node in reversed(topo):
            node._backward()