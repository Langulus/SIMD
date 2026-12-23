///                                                                           
/// Langulus::SIMD                                                            
/// Copyright (c) 2019 Dimo Markov <team@langulus.com>                        
/// Part of the Langulus framework, see https://langulus.com                  
///                                                                           
/// SPDX-License-Identifier: MIT                                              
///                                                                           
#pragma once
#include "../Attempt.hpp"


namespace Langulus::SIMD::Inner
{
   /// Used to detect missing SIMD routine                                    
   LANGULUS(INLINED)
   constexpr No RoundSIMD(CT::NotSIMD auto) noexcept { return {}; }

   /// Get rounded values via SIMD                                            
   ///   @param value the register                                            
   ///   @return the rounded values                                           
   template<CT::SIMD R> LANGULUS(INLINED)
   auto RoundSIMD(R const& value) noexcept {
      using T = TypeOf<R>;
      static_assert(CT::Real<T>, "Suboptimal and pointless for whole numbers");
      (void)value;

      /*#if LANGULUS_COMPILER(CLANG) and LANGULUS(DEBUG)
         //WORKAROUND for a Clang bug, see:                                   
         //WORKAROUND https://github.com/simd-everywhere/simde/issues/1014    
         //TODO should be fixed - test it and remove the workaround eventually
         return No {};
      #else*/
         #if LANGULUS_SIMD(128BIT) or LANGULUS_SIMD(256BIT) or LANGULUS_SIMD(512BIT)
            [[maybe_unused]]
            constexpr auto STYLE = SIMDE_MM_FROUND_TO_NEAREST_INT
                                 | SIMDE_MM_FROUND_NO_EXC;
         #endif

         #if LANGULUS_SIMD(128BIT)
            if constexpr (CT::SIMD128<R>) {
               if      constexpr (CT::Real32<T>)   return R {simde_mm_round_ps(value, STYLE)};
               else if constexpr (CT::Real64<T>)   return R {simde_mm_round_pd(value, STYLE)};
               else static_assert(false, "Unsupported type for 16-byte package");
            }
            else
         #endif
         #if LANGULUS_SIMD(256BIT)
            if constexpr (CT::SIMD256<R>) {
               if      constexpr (CT::Real32<T>)   return R {simde_mm256_round_ps(value, STYLE)};
               else if constexpr (CT::Real64<T>)   return R {simde_mm256_round_pd(value, STYLE)};
               else static_assert(false, "Unsupported type for 32-byte package");
            }
            else
         #endif
         #if LANGULUS_SIMD(512BIT)
            if constexpr (CT::SIMD512<R>) {
               if      constexpr (CT::Real32<T>)   return R {simde_mm512_roundscale_ps(value, STYLE)};
               else if constexpr (CT::Real64<T>)   return R {simde_mm512_roundscale_pd(value, STYLE)};
               else static_assert(false, "Unsupported type for 64-byte package");
            }
            else
         #endif
         static_assert(false, "Unsupported type");
      //#endif
   }
   
   /// Get rounded values as constexpr, if possible                           
   ///   @tparam FORCE_OUT the desired element type (lossless if void)        
   ///   @param value scalar/vector to operate on                             
   ///   @return the rounded scalar/vector                                    
   template<CT::NoIntent FORCE_OUT = void> LANGULUS(INLINED)
   constexpr auto RoundConstexpr(auto const& value) noexcept {
      return AttemptUnary<0, FORCE_OUT>(value, nullptr,
         []<class E>(const E& f) noexcept -> E {
            static_assert(CT::Signed<E>, "Pointless for unsigned numbers");
            return std::round(f);
         }
      );
   }

   /// Get rounded values as a register, if possible                          
   ///   @tparam FORCE_OUT the desired element type (lossless if void)        
   ///   @param value scalar/vector/register to operate on                    
   ///   @return the rounded scalar/vector/register                           
   template<CT::NoIntent FORCE_OUT = void> LANGULUS(INLINED)
   auto Round(auto const& value) noexcept {
      return AttemptUnary<0, FORCE_OUT>(value,
         []<class R>(const R& v) noexcept {
            LANGULUS_SIMD_VERBOSE("Rounded (SIMD) as ", NameOf<R>());
            return RoundSIMD(v);
         },
         []<class E>(const E& v) noexcept -> E {
            static_assert(CT::Signed<E>, "Pointless for unsigned numbers");
            LANGULUS_SIMD_VERBOSE("Rounded (Fallback) ", v, " (", NameOf<E>(), ")");
            return std::round(v);
         }
      );
   }
}

namespace Langulus::SIMD
{
   LANGULUS_SIMD_ARITHMETHIC_UNARY_API(Round)
}