import numpy as np


class ConvolutionLayer:
    def __init__(self, in_channels, out_channels, kernel_size, stride=1):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride

        self.weights = np.random.rand(
            out_channels, in_channels, kernel_size, kernel_size
        ).astype(np.float32)
        self.bias = np.random.rand(out_channels).astype(np.float32)

        self.inputs = None
        self.has_weights = True

    def forward(self, inputs):
        """Forward pass for a convolution layer

        Args:
            inputs (np.ndarray):
                array of shape
                (batch_size, in_channels, height, width)

        Returns: (np.ndarray):
            array of shape
            (batch_size, out_channels, new_height, new_width)
        """

        
        self.inputs = inputs
        batch_size, self.in_channels, in_height, in_width = inputs.shape
        new_height = ((in_height - self.kernel_size) // self.stride) + 1
        new_width = ((in_width - self.kernel_size) // self.stride) + 1
        result = np.zeros((batch_size, self.out_channels, new_height, new_width))


        for batch_num in range(batch_size):

            for channel in range(self.in_channels):

                for output_num in range(self.out_channels):

                    for height_counter in range(new_height):

                        for width_counter in range(new_width):

                            height = height_counter * self.stride
                            width = width_counter * self.stride

                            new_matrix = inputs[batch_num, channel, height:(height+self.kernel_size), width:(width+self.kernel_size)]
                            multweights = np.multiply(new_matrix, self.weights[output_num]) 
                            result[batch_num, output_num, height_counter, width_counter] += np.sum(multweights) + self.bias[output_num] 

        return result   
    
    def backward(self, d_outputs):
        """Backward pass of convolution layer

        Args:
            d_outputs (np.ndarray):
                derivative of loss with respect to the output
                of the layer. Will have shape
                (batch_size, out_channels, new_height, new_width)

        Returns: (dict):
            Dictionary containing the derivatives of loss with respect to
            the weights and bias and input of the layer. The keys of
            the dictionary should be "d_weights", "d_bias", and "d_input"

        """

        if self.inputs is None:
            raise NotImplementedError(
                "Need to call forward function before backward function"
            )

        batch_size, out_channel, new_height, new_width = d_outputs.shape  # get dim

        d_weights = np.zeros_like(self.weights)
        d_bias = np.zeros_like(self.bias)
        d_input = np.zeros_like(self.inputs)

        for batch in range(batch_size):
                    for out_num in range(out_channel):
                        for height in range(new_height):
                            for width in range(new_width):

                                h_start = height * self.stride
                                w_start = width * self.stride

                                d_bias[out_num] += d_outputs[batch, out_num, height, width] 
                                window =  self.inputs[batch, :, height : height + self.kernel_size, width : width+ self.kernel_size]
                                d_weights[out_num] += np.multiply(d_outputs[batch, out_num, height, width] , window)
                                output_window = d_outputs[batch, out_num, height, width]
                                d_input[batch, :, height : height + self.kernel_size, width : width + self.kernel_size] +=  np.multiply(output_window , self.weights[out_num])


        return {"d_weights": d_weights, "d_bias": d_bias, "d_out": d_input}

    def update(self, d_weights, d_bias, learning_rate):

        self.weights = self.weights - learning_rate*d_weights
        self.bias = self.bias - learning_rate*d_bias


class Flatten:
    def __init__(self):
        self.inputs_shape = None
        self.has_weights = False

    def forward(self, inputs):
        self.inputs_shape = inputs.shape
        return inputs.reshape(inputs.shape[0], -1)

    def backward(self, d_outputs):
        return {"d_out": d_outputs.reshape(self.inputs_shape)}


class LinearLayer:
    def __init__(self, in_features, out_features):
        self.in_features = in_features
        self.out_features = out_features

        self.weights = np.random.rand(out_features, in_features).astype(np.float32)
        self.bias = np.random.rand(out_features).astype(np.float32)

        self.inputs = None
        self.has_weights = True

    def forward(self, inputs):
        """Forward pass for a linear layer

        Args:
            inputs (np.ndarray):
                array of shape (batch_size, in_features)

        Returns:
            np.ndarray: array of shape (batch_size, out_features)
        """
        if inputs is None:
            raise ValueError("Input 'inputs' cannot be None.")

        self.inputs = inputs
        result = np.zeros((inputs.shape[0], self.out_features))

        for batch in range(inputs.shape[0]):
            product = np.dot(inputs[batch], self.weights.T)
            final = np.add(product, self.bias)
            result[batch] = final

        return result


    def backward(self, d_outputs):
        """Backward pass of Linear layer

        Args:
            d_outputs (np.ndarray):
                derivative of loss with respect to the output
                of the layer. Will have shape
                (batch_size, out_features)

        Returns: (dict):
            Dictionary containing the derivatives of loss with respect to
            the weights and bias and input of the layer. The keys of
            the dictionary should be "d_weights", "d_bias", and "d_input"
        """
        if self.inputs is None:
            raise NotImplementedError(
                "Need to call forward function before backward function"
            )

        batch_size = d_outputs.shape[0]
        d_weights = np.dot(d_outputs.T,self.inputs) 
        d_bias = np.sum(d_outputs , axis=0)
        d_input = np.dot(d_outputs, self.weights)

        return {"d_weights": d_weights, "d_bias": d_bias, "d_out": d_input}



    def update(self, d_weights, d_bias, learning_rate):

        self.weights = self.weights - learning_rate*d_weights
        self.bias = self.bias - learning_rate*d_bias
       