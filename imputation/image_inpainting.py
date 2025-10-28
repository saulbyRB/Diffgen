# diffgen/imputation/image_inpainting.py

from typing import Optional
from .base import BaseImputer
import torch
import gc

class DiffusionImputer(BaseImputer):
    def __init__(self, sampler, diffusion_process, score_model, device='cuda'):
        self.sampler = sampler
        self.diffusion_process = diffusion_process
        self.score_model = score_model
        self.device = device

    def impute(self, observed_images, masks,
               t_start=1.0,
               t_end=1e-3,
               n_steps=500,
               y: Optional[torch.Tensor] = None,
               return_trajectory: bool = False,
               batch_size=None):
        """
        observed_images: (B, C, H, W) - imágenes con valores verdaderos en zonas visibles
        masks: (B, C, H, W) - 1 donde hay datos observados, 0 donde hay missing
        batch_size: tamaño de lote para procesar en batches (opcional)
        """
        # Procesar en batches si se especifica batch_size
        if batch_size is not None and observed_images.shape[0] > batch_size:
            return self._impute_in_batches(observed_images, masks, t_start, t_end, n_steps, 
                                          return_trajectory, batch_size)
        
        # Asegurar que estamos en modo de evaluación
        self.score_model.eval()
        
        # Liberar memoria antes de empezar
        torch.cuda.empty_cache()
        gc.collect()

        # 1. Generar ruido gaussiano del mismo tamaño
        noise = torch.randn_like(observed_images)

        # 2. Inicializar imagen combinando zonas observadas y ruido donde falta
        x_init = observed_images * masks + noise * (1 - masks)

        # 3. Usar el sampler con máscara para imputar
        with torch.no_grad():  # Crucial para ahorrar memoria
            recon_images_t = self.sampler.sample_with_mask(
                x_init=x_init,
                mask=masks,
                t_start=t_start,
                t_end=t_end,
                n_steps=n_steps,
                y=y,
                return_trajectory=return_trajectory
            )

        # Liberar memoria después de completar
        torch.cuda.empty_cache()
        gc.collect()

        return recon_images_t
    
    def _impute_in_batches(self, observed_images,
                           masks, t_start,
                           t_end, n_steps,
                           y, 
                          return_trajectory, batch_size):
        """
        Procesa imágenes en batches para evitar problemas de memoria
        """
        total_images = observed_images.shape[0]
        num_batches = (total_images + batch_size - 1) // batch_size
        
        if return_trajectory:
            # Si necesitamos la trayectoria, inicializar tensor resultado
            first_batch = min(batch_size, total_images)
            # Hacer una pasada inicial para determinar el tamaño de salida
            sample_result = self.impute(
                observed_images[:first_batch], 
                masks[:first_batch],
                t_start, t_end, n_steps,y=y,
                return_trajectory=True
            )
            # Inicializar el tensor resultado completo
            result_shape = list(sample_result.shape)
            result_shape[0] = total_images  # Ajustar batch dimension
            all_results = torch.empty(result_shape, device=self.device)
            all_results[:first_batch] = sample_result
            
            # Procesar el resto de batches
            for i in range(1, num_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, total_images)
                
                batch_result = self.impute(
                    observed_images[start_idx:end_idx],
                    masks[start_idx:end_idx],
                    t_start, t_end, n_steps,y=y,
                    return_trajectory=True
                )
                
                all_results[start_idx:end_idx] = batch_result
                
                # Liberar memoria
                del batch_result
                torch.cuda.empty_cache()
                gc.collect()
                
            return all_results
        else:
            # Si solo necesitamos el resultado final, más fácil
            results = []
            
            for i in range(num_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, total_images)
                
                batch_result = self.impute(
                    observed_images[start_idx:end_idx],
                    masks[start_idx:end_idx],
                    t_start, t_end, n_steps,y=y,
                    return_trajectory=False
                )
                
                results.append(batch_result)
                
                # Liberar memoria
                torch.cuda.empty_cache()
                gc.collect()
                
            # Concatenar todos los resultados