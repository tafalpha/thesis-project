function [q, powernet] = predictions(input_data)

    ANN_q = load('ANN1.mat'); 
    ANN_mref = load('ANN5LM_100.mat'); 
    ANN_powernet = load('Hybridlm_5_100_DD_afterdev_35_dev2std.mat'); 

    net_q = ANN_q.net;  
    net_mref = ANN_mref.net;  
    net_powernet = ANN_powernet.net;  

    
    predictions_ANN_q = net_q(input_data); 
    q = predictions_ANN_q(1);  

    predictions_ANN_mref = net_mref(input_data);  
    mref = predictions_ANN_mref(2);  

    
    inputs_ANN_powernet = [input_data; mref];  
   
    predictions_ANN_powernet = net_powernet(inputs_ANN_powernet);  
    powernet = predictions_ANN_powernet;  

end