import joblib 
import pandas as pd
MODEL_PATH='models/predict_flag_invoice.pkl'

def load_model(model_path:str=MODEL_PATH):
    """ load the training model of the predicting the freight cost """
    with open(model_path,'rb') as f:
        model=joblib.load(f)
        return model

def load_scaler(scaler_path:str='models/scaler.pkl'):
    with open(scaler_path,'rb') as f:
        scaler=joblib.load(f)
        return scaler
def predict_invoice_flagging(input_data):
    
    """ predict Freight cost for new vendor invoice.
    parameter 
    ______________
    
    input_data:dict
    returns
    ____________________
    
    pd.DataFrame with predicted freight cost
    """

    model=load_model()
    scaler=load_scaler()
    input_df=pd.DataFrame(input_data)
    input_scaled=scaler.transform(input_df)
    input_df['Predicted Flag']=model.predict(input_scaled).round()
    return input_df
if __name__== "__main__":
    #Example as input to predict freight cost for the vendor
    sample_data={
        'total_invoice_quantity':[50],
        'total_invoice_dollars':[353.6],
        'total_freight':[1.73],
        'total_item_quantity':[163],
        'total_item_dollars':[3533.0]
    }
    prediction=predict_invoice_flagging(sample_data)
    print(prediction)
    
  
    